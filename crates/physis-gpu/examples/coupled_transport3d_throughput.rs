//! Measures the 3D coupled (staggered-velocity) thermal step against the CPU
//! reference: wall-clock throughput at 32³ and 64³, GPU-only time from
//! timestamp queries, and the census-audited energy drift.
//!
//! ```text
//! cargo run --release -p physis-gpu --example coupled_transport3d_throughput -- \
//!     --sizes 32,64 --steps 20 --repeat 3
//! ```

use std::error::Error;
use std::f64::consts::PI;
use std::time::Instant;

use physis_discir::{
    AdvectionDiffusion3D, AdvectionScheme, Bounds3D, FaceVector3D, Grid3D as CpuGrid3D, Location3D,
    Scalar3D, TimeScheme,
};
use physis_gpu::{
    AdvectionScheme3D, ConservationAudit3D, CoupledModel3D, Device, DsTransportSolver3D, Grid3D,
    TimeScheme3D,
};

const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const BASE_SPEED: f64 = 0.05;
const SWIRL_SPEED: f64 = 0.15;
const PERIOD: f64 = 1.5;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu 3D coupled transport throughput benchmark");
    println!("  adapter:      {}", device.info().name);
    println!("  backend:      {}", device.info().backend);

    for &n in &options.sizes {
        run_size(&device, n, &options)?;
    }
    Ok(())
}

fn swirl(t: f64) -> f64 {
    SWIRL_SPEED * (0.5 + 0.5 * (2.0 * PI * t / PERIOD).cos())
}

fn analytic_velocity(x: f64, y: f64, z: f64, t: f64) -> [f64; 3] {
    let amplitude = swirl(t);
    let u = BASE_SPEED + amplitude * (PI * x).sin() * (PI * y).cos() * (PI * z).cos();
    let v = -amplitude * (PI * x).cos() * (PI * y).sin() * (PI * z).cos();
    [u, v, 0.0]
}

struct VelocityFields {
    cpu: FaceVector3D,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
}

fn velocity_fields(cpu_grid: &CpuGrid3D, t: f64) -> VelocityFields {
    let n = cpu_grid.nx();
    let dx = cpu_grid.dx();
    let dy = cpu_grid.dy();
    let dz = cpu_grid.dz();
    let mut ux = Scalar3D::x_face(cpu_grid.clone());
    let mut vy = Scalar3D::y_face(cpu_grid.clone());
    let mut wz = Scalar3D::z_face(cpu_grid.clone());
    let mut x = vec![0.0; (n + 1) * n * n];
    let mut y = vec![0.0; n * (n + 1) * n];
    let mut z = vec![0.0; n * n * (n + 1)];
    for k in 0..n {
        for j in 0..n {
            for i in 0..=n {
                let value = analytic_velocity(
                    i as f64 * dx,
                    (j as f64 + 0.5) * dy,
                    (k as f64 + 0.5) * dz,
                    t,
                )[0];
                ux.set_value(i, j, k, value);
                x[i + (n + 1) * (j + n * k)] = value;
            }
        }
    }
    for k in 0..n {
        for j in 0..=n {
            for i in 0..n {
                let value = analytic_velocity(
                    (i as f64 + 0.5) * dx,
                    j as f64 * dy,
                    (k as f64 + 0.5) * dz,
                    t,
                )[1];
                vy.set_value(i, j, k, value);
                y[i + n * (j + (n + 1) * k)] = value;
            }
        }
    }
    for k in 0..=n {
        for j in 0..n {
            for i in 0..n {
                let value = analytic_velocity(
                    (i as f64 + 0.5) * dx,
                    (j as f64 + 0.5) * dy,
                    k as f64 * dz,
                    t,
                )[2];
                wz.set_value(i, j, k, value);
                z[i + n * (j + n * k)] = value;
            }
        }
    }
    let mut cpu = FaceVector3D {
        x: ux,
        y: vy,
        z: wz,
    };
    cpu.set_bounds(Bounds3D::neumann());
    VelocityFields { cpu, x, y, z }
}

fn run_size(device: &Device, n: u32, options: &Options) -> Result<(), Box<dyn Error>> {
    let cpu_grid = CpuGrid3D::cube(1.0, n as usize)?;
    let gpu_grid = Grid3D::cube(n)?;
    let dx = cpu_grid.dx();
    let nx = n as usize;
    let mut capacity = vec![0.0; gpu_grid.len()];
    let mut diffusivity = vec![0.0; gpu_grid.len()];
    let mut field = vec![0.0; gpu_grid.len()];
    let mut cpu_capacity = Scalar3D::constant(cpu_grid.clone(), Location3D::Cell, FLUID_CAPACITY);
    let mut cpu_diffusivity =
        Scalar3D::constant(cpu_grid.clone(), Location3D::Cell, FLUID_DIFFUSIVITY);
    let mut cpu_field = Scalar3D::cell(cpu_grid.clone());
    for z in 0..nx {
        for y in 0..nx {
            for x in 0..nx {
                let [cx, cy, cz] = cpu_grid.cell_center(x, y, z);
                let radius =
                    ((cx - 0.5) * (cx - 0.5) + (cy - 0.5) * (cy - 0.5) + (cz - 0.5) * (cz - 0.5))
                        .sqrt();
                let inside = radius <= 0.3;
                let (cap, diff) = if inside {
                    (SOLID_CAPACITY, SOLID_DIFFUSIVITY)
                } else {
                    (FLUID_CAPACITY, FLUID_DIFFUSIVITY)
                };
                let index = gpu_grid.index(x as u32, y as u32, z as u32);
                capacity[index] = cap;
                diffusivity[index] = diff;
                cpu_capacity.set_value(x, y, z, cap);
                cpu_diffusivity.set_value(x, y, z, diff);
                let value =
                    300.0 + 20.0 * (PI * cx).sin() * (PI * cy).cos() + 10.0 * (PI * cz).sin();
                field[index] = value;
                cpu_field.set_value(x, y, z, value);
            }
        }
    }

    let initial = velocity_fields(&cpu_grid, 0.0);
    let model = CoupledModel3D::new(
        dx,
        dx,
        dx,
        initial.x.clone(),
        initial.y.clone(),
        initial.z.clone(),
        capacity.clone(),
        diffusivity.clone(),
        0.5,
    )
    .with_scheme(AdvectionScheme3D::SecondOrderUpwind)
    .with_time(TimeScheme3D::Heun);
    let mut solver = DsTransportSolver3D::new_coupled(device, gpu_grid, model)?;
    let dt = 0.9 * solver.stable_dt();

    // The momentum step produces a fresh face velocity every step; precompute
    // the analytic sequence so the timed region is the thermal step (velocity
    // upload plus stage and balance dispatches), not the field synthesis.
    let velocities: Vec<VelocityFields> = (0..options.steps)
        .map(|step| velocity_fields(&cpu_grid, step as f64 * dt))
        .collect();
    let mut cpu_model = AdvectionDiffusion3D::from_fields(initial.cpu, cpu_diffusivity.clone())
        .with_capacity(cpu_capacity.clone())
        .with_scheme(AdvectionScheme::SecondOrderUpwind)
        .with_time(TimeScheme::Heun)
        .with_bounds(Bounds3D::neumann());

    let cells = gpu_grid.cells() as f64;
    let volume = solver.cell_volume();

    // Warm up the pipeline and settle the driver before timing.
    solver.upload_state(&field)?;
    solver.update_velocity(&velocities[0].x, &velocities[0].y, &velocities[0].z)?;
    solver.step(dt)?;
    solver.read_f64()?;

    let mut best_wall = f64::INFINITY;
    let mut best_gpu = f64::INFINITY;
    let mut latest = Vec::new();
    for _ in 0..options.repeat {
        solver.upload_state(&field)?;
        let mut audit = ConservationAudit3D::new(gpu_grid, volume, &capacity, &field);
        let started = Instant::now();
        for velocity in &velocities {
            solver.update_velocity(&velocity.x, &velocity.y, &velocity.z)?;
            solver.step(dt)?;
        }
        latest = solver.read_f64()?;
        let wall = started.elapsed().as_secs_f64();
        best_wall = best_wall.min(wall);
        let (inflow, outflow) = solver.boundary_totals();
        audit.record(&latest, inflow, outflow);
        if let Some(gpu) = solver.gpu_timings() {
            best_gpu = best_gpu.min(gpu.seconds);
        }
        let throughput = cells * f64::from(options.steps) / wall;
        println!(
            "  {n}^3: wall {wall:.6} s, {throughput:.3e} cells/s, drift {:.3e}",
            audit.relative_drift()
        );
    }

    // CPU reference on the identical field, velocity sequence and step.
    let mut state = cpu_field.clone();
    let cpu_started = Instant::now();
    for velocity in &velocities {
        cpu_model.velocity = velocity.cpu.clone();
        state = state.advance(&cpu_model, dt)?.state;
    }
    let cpu_wall = cpu_started.elapsed().as_secs_f64();
    let cpu_throughput = cells * f64::from(options.steps) / cpu_wall;

    let mut worst = 0.0_f64;
    for z in 0..n {
        for y in 0..n {
            for x in 0..n {
                let expected = state.value(x as isize, y as isize, z as isize);
                let index = gpu_grid.index(x, y, z);
                worst = worst.max((latest[index] - expected).abs() / expected.abs().max(1.0));
            }
        }
    }

    let gpu_throughput = cells * f64::from(options.steps) / best_wall;
    println!(
        "  {n}^3: {} cells, {} steps, dt {dt:.4e} s",
        gpu_grid.cells(),
        options.steps
    );
    println!("    CPU:      {cpu_wall:.6} s, {cpu_throughput:.3e} cells/s");
    println!(
        "    GPU wall: {best_wall:.6} s, {gpu_throughput:.3e} cells/s, {:.1}x CPU",
        gpu_throughput / cpu_throughput
    );
    if best_gpu.is_finite() {
        println!(
            "    GPU only: {best_gpu:.6} s, {:.3e} cells/s, host-device gap {:.3} ms/step",
            cells * f64::from(options.steps) / best_gpu,
            (best_wall - best_gpu) * 1.0e3 / f64::from(options.steps)
        );
    } else {
        println!("    GPU only: timestamp queries unavailable on this adapter");
    }
    println!(
        "    agreement vs CPU f64 after {} steps: {worst:.3e} max relative",
        options.steps
    );
    Ok(())
}

struct Options {
    sizes: Vec<u32>,
    steps: u32,
    repeat: u32,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            sizes: vec![32, 64],
            steps: 20,
            repeat: 3,
        };
        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--sizes" => {
                    let text = value()?;
                    options.sizes = text
                        .split(',')
                        .map(|part| part.parse().map_err(|_| "bad --sizes".to_owned()))
                        .collect::<Result<_, _>>()?;
                }
                "--steps" => {
                    options.steps = value()?.parse().map_err(|_| "bad --steps".to_owned())?;
                }
                "--repeat" => {
                    options.repeat = value()?.parse().map_err(|_| "bad --repeat".to_owned())?;
                }
                other => return Err(format!("unknown option {other}")),
            }
        }
        Ok(options)
    }
}
