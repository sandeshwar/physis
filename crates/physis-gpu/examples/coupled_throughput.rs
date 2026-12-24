//! Measures the coupled (staggered-velocity) thermal step against the CPU
//! reference: wall-clock throughput at 512² and 1280² and the GPU-only time
//! from timestamp queries.
//!
//! ```text
//! cargo run --release -p physis-gpu --example coupled_throughput -- \
//!     --nx 512 --steps 40 --repeat 3
//! cargo run --release -p physis-gpu --example coupled_throughput -- \
//!     --nx 1280 --steps 20 --repeat 3
//! ```

use std::error::Error;
use std::time::Instant;

use physis_discir::flow::{FlowConfig, IncompressibleFlow};
use physis_discir::{Grid2D, Location, Region, Scalar2D};
use physis_gpu::{CoupledModel, Device, DsTransportSolver, Grid};

const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const AMBIENT: f64 = 293.0;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu coupled thermal step throughput");
    println!("  adapter:      {}", device.info().name);
    println!("  backend:      {}", device.info().backend);

    let fixture = fixture(options.nx, options.speed);
    let gpu_grid = fixture.gpu_grid;
    let model = CoupledModel::new(
        fixture.cpu_grid.dx(),
        fixture.cpu_grid.dy(),
        fixture.vx_flat.clone(),
        fixture.vy_flat.clone(),
        fixture.capacity_gpu.clone(),
        fixture.diffusivity_gpu.clone(),
        0.5,
    )
    .with_body(fixture.body_mask.clone());

    let mut solver = DsTransportSolver::new_coupled(&device, gpu_grid, model)?;
    let dt = solver.stable_dt();
    let cells = gpu_grid.cells() as f64;
    println!(
        "  grid:         {}x{} cells ({} faces), {} steps, {} repeat(s)",
        options.nx,
        options.nx,
        fixture.vx_flat.len() + fixture.vy_flat.len(),
        options.steps,
        options.repeat
    );
    println!("  dt:           {dt:.6e} s");

    // Warm-up so Metal's pipeline cache and the command buffer are steady.
    solver.upload_state(&fixture.temperature_gpu)?;
    solver.step(dt)?;
    solver.step(dt)?;
    solver.read_f64()?;

    let mut best_gpu = f64::INFINITY;
    for repeat in 0..options.repeat {
        solver.upload_state(&fixture.temperature_gpu)?;
        let start = Instant::now();
        for _ in 0..options.steps {
            solver.step(dt)?;
        }
        let latest = solver.read_f64()?;
        let elapsed = start.elapsed().as_secs_f64();
        best_gpu = best_gpu.min(elapsed);
        let throughput = cells * f64::from(options.steps) / elapsed;
        println!(
            "  gpu run {repeat}: wall {elapsed:.6} s, {throughput:.3e} cells/s, T[0] {:.6}",
            latest[gpu_grid.index(0, 0)]
        );
        if let Some(gpu) = solver.gpu_timings() {
            println!(
                "    gpu-only:   {} steps in {:.6} s, {:.3e} cells/s",
                gpu.steps,
                gpu.seconds,
                cells * f64::from(gpu.steps) / gpu.seconds
            );
        }
    }

    // CPU reference: the same coupled thermal model `physis-discir` runs.
    let mut flow = IncompressibleFlow::new(fixture.cpu_grid.clone(), FlowConfig::new(1.0e-6))?;
    flow.set_velocity(fixture.velocity.clone());
    let cpu_model = flow.thermal_model(&fixture.capacity, &fixture.diffusivity);
    let mut temperature = fixture.temperature.clone();
    let cpu_start = Instant::now();
    for _ in 0..options.steps {
        temperature = temperature.advance(&cpu_model, dt)?.state;
    }
    let cpu_elapsed = cpu_start.elapsed().as_secs_f64();
    let cpu_throughput = cells * f64::from(options.steps) / cpu_elapsed;
    println!(
        "  cpu:          wall {cpu_elapsed:.6} s, {cpu_throughput:.3e} cells/s, T[0] {:.6}",
        temperature.value(0, 0)
    );
    println!(
        "  best gpu:     {best_gpu:.6} s, {:.3e} cells/s, speed-up {:.2}x over cpu",
        cells * f64::from(options.steps) / best_gpu,
        cpu_elapsed / best_gpu
    );
    Ok(())
}

struct Options {
    nx: u32,
    steps: u32,
    repeat: u32,
    speed: f64,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            nx: 512,
            steps: 20,
            repeat: 3,
            speed: 0.1,
        };
        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--nx" => options.nx = value()?.parse().map_err(|_| "bad --nx".to_owned())?,
                "--steps" => {
                    options.steps = value()?.parse().map_err(|_| "bad --steps".to_owned())?;
                }
                "--repeat" => {
                    options.repeat = value()?.parse().map_err(|_| "bad --repeat".to_owned())?;
                }
                "--speed" => {
                    options.speed = value()?.parse().map_err(|_| "bad --speed".to_owned())?;
                }
                other => return Err(format!("unknown option {other}")),
            }
        }
        Ok(options)
    }
}

struct Fixture {
    cpu_grid: Grid2D,
    gpu_grid: Grid,
    capacity: Scalar2D,
    diffusivity: Scalar2D,
    velocity: physis_discir::FaceVector2D,
    temperature: Scalar2D,
    vx_flat: Vec<f64>,
    vy_flat: Vec<f64>,
    capacity_gpu: Vec<f64>,
    diffusivity_gpu: Vec<f64>,
    temperature_gpu: Vec<f64>,
    body_mask: Vec<bool>,
}

/// A Taylor-Green velocity that vanishes on the walls, zeroed on every face
/// touching the immersed body, plus a hot body in a cooler fluid.
fn fixture(nx: u32, speed: f64) -> Fixture {
    let nxu = nx as usize;
    let cpu_grid = Grid2D::square(1.0, nxu).expect("cpu grid");
    let gpu_grid = Grid::new(nx, nx).expect("gpu grid");
    let dx = cpu_grid.dx();
    let dy = cpu_grid.dy();
    let body = Region::disk(&cpu_grid, [0.5, 0.5], 0.14);

    let mut capacity = Scalar2D::constant(cpu_grid.clone(), Location::Cell, FLUID_CAPACITY);
    let mut diffusivity = Scalar2D::constant(cpu_grid.clone(), Location::Cell, FLUID_DIFFUSIVITY);
    let mut body_mask = vec![false; nxu * nxu];
    for y in 0..nxu {
        for x in 0..nxu {
            if body.contains(x, y) {
                body_mask[y * nxu + x] = true;
                capacity.set_value(x, y, SOLID_CAPACITY);
                diffusivity.set_value(x, y, SOLID_DIFFUSIVITY);
            }
        }
    }

    let mut ux = Scalar2D::x_face(cpu_grid.clone());
    let mut vy = Scalar2D::y_face(cpu_grid.clone());
    let mut vx_flat = vec![0.0; (nxu + 1) * nxu];
    let mut vy_flat = vec![0.0; nxu * (nxu + 1)];
    for j in 0..nxu {
        for i in 0..=nxu {
            let x = i as f64 * dx;
            let y = (j as f64 + 0.5) * dy;
            let value = speed * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos();
            let west = i > 0 && body.contains(i - 1, j);
            let east = i < nxu && body.contains(i, j);
            let value = if west || east { 0.0 } else { value };
            ux.set(i, j, [value]);
            vx_flat[j * (nxu + 1) + i] = value;
        }
    }
    for j in 0..=nxu {
        for i in 0..nxu {
            let x = (i as f64 + 0.5) * dx;
            let y = j as f64 * dy;
            let value =
                -speed * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin();
            let south = j > 0 && body.contains(i, j - 1);
            let north = j < nxu && body.contains(i, j);
            let value = if south || north { 0.0 } else { value };
            vy.set(i, j, [value]);
            vy_flat[j * nxu + i] = value;
        }
    }
    let velocity = physis_discir::FaceVector2D { x: ux, y: vy };

    let mut temperature = Scalar2D::cell(cpu_grid.clone());
    let mut temperature_gpu = vec![0.0; gpu_grid.len()];
    let mut capacity_gpu = vec![0.0; gpu_grid.len()];
    let mut diffusivity_gpu = vec![0.0; gpu_grid.len()];
    for y in 0..nxu {
        for x in 0..nxu {
            let cx = (x as f64 + 0.5) * dx - 0.5;
            let cy = (y as f64 + 0.5) * dy - 0.5;
            let value = AMBIENT + 250.0 * (-(cx * cx + cy * cy) / 0.02).exp();
            temperature.set_value(x, y, value);
            let index = gpu_grid.index(x as u32, y as u32);
            temperature_gpu[index] = value;
            capacity_gpu[index] = capacity.value(x as isize, y as isize);
            diffusivity_gpu[index] = diffusivity.value(x as isize, y as isize);
        }
    }

    Fixture {
        cpu_grid,
        gpu_grid,
        capacity,
        diffusivity,
        velocity,
        temperature,
        vx_flat,
        vy_flat,
        capacity_gpu,
        diffusivity_gpu,
        temperature_gpu,
        body_mask,
    }
}
