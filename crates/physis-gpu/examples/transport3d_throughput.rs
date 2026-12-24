//! Measures the 3D double-single flux-form transport solver against the CPU
//! reference: wall-clock throughput at two cube sizes, GPU-only time from
//! timestamp queries, and the census-audited energy drift.
//!
//! ```text
//! cargo run --release -p physis-gpu --example transport3d_throughput -- \
//!     --sizes 64,128 --steps 20 --repeat 5
//! ```

use std::error::Error;
use std::time::Instant;

use physis_discir::{
    AdvectionDiffusion3D, AdvectionScheme, Bounds3D, CflControl3D, FaceVector3D,
    Grid3D as CpuGrid3D, Location3D, Scalar3D, TimeScheme,
};
use physis_gpu::{ConservationAudit3D, Device, DsTransportSolver3D, Grid3D, TransportModel3D};

const AMBIENT: f64 = 300.0;
const HOT: f64 = 400.0;
const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const SPHERE_RADIUS: f64 = 0.15;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu 3D transport throughput benchmark");
    println!("  adapter:      {}", device.info().name);
    println!("  backend:      {}", device.info().backend);

    for &n in &options.sizes {
        run_size(&device, n, &options)?;
    }
    Ok(())
}

fn run_size(device: &Device, n: u32, options: &Options) -> Result<(), Box<dyn Error>> {
    let gpu_grid = Grid3D::cube(n)?;
    let cpu_grid = CpuGrid3D::cube(1.0, n as usize)?;
    let dx = cpu_grid.dx();
    let fixture = Fixture::build(gpu_grid, &cpu_grid);

    let cpu_model = fixture.cpu_model(&cpu_grid);
    let dt = CflControl3D::new(0.5)
        .stable_dt(&cpu_model)
        .ok_or("the fixture has no finite CFL limit")?;
    let model = TransportModel3D::new(
        dx,
        dx,
        dx,
        [0.0, 0.0, 0.0],
        fixture.capacity.clone(),
        fixture.diffusivity.clone(),
        0.5,
    )
    .with_scheme(physis_gpu::AdvectionScheme3D::SecondOrderUpwind)
    .with_time(physis_gpu::TimeScheme3D::Heun);

    let mut solver = DsTransportSolver3D::new(device, gpu_grid, model)?;
    assert!((solver.stable_dt() - dt).abs() <= 1.0e-12 * dt);

    // Warm up the pipeline and settle the driver before timing.
    solver.upload_state(&fixture.field)?;
    solver.step(dt)?;
    solver.read_f64()?;

    let cells = gpu_grid.cells() as f64;
    let volume = solver.cell_volume();
    let mut best_wall = f64::INFINITY;
    let mut best_gpu = f64::INFINITY;
    let mut latest = Vec::new();
    for _ in 0..options.repeat {
        solver.upload_state(&fixture.field)?;
        solver.read_f64()?;
        let mut audit =
            ConservationAudit3D::new(gpu_grid, volume, &fixture.capacity, &fixture.field);
        let started = Instant::now();
        for _ in 0..options.steps {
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

    // CPU reference on the identical data and step count.
    let mut state = fixture.cpu_field.clone();
    let cpu_started = Instant::now();
    for _ in 0..options.steps {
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

struct Fixture {
    capacity: Vec<f64>,
    diffusivity: Vec<f64>,
    field: Vec<f64>,
    cpu_field: Scalar3D,
}

impl Fixture {
    fn build(gpu_grid: Grid3D, cpu_grid: &CpuGrid3D) -> Self {
        let n = gpu_grid.nx();
        let mut capacity = vec![0.0; gpu_grid.len()];
        let mut diffusivity = vec![0.0; gpu_grid.len()];
        let mut field = vec![0.0; gpu_grid.len()];
        let mut cpu_field = Scalar3D::constant(cpu_grid.clone(), Location3D::Cell, AMBIENT);
        let centre = 0.5;
        for z in 0..n {
            for y in 0..n {
                for x in 0..n {
                    let [cx, cy, cz] = cpu_grid.cell_center(x as usize, y as usize, z as usize);
                    let inside = ((cx - centre) * (cx - centre)
                        + (cy - centre) * (cy - centre)
                        + (cz - centre) * (cz - centre))
                        .sqrt()
                        <= SPHERE_RADIUS;
                    let index = gpu_grid.index(x, y, z);
                    capacity[index] = if inside {
                        SOLID_CAPACITY
                    } else {
                        FLUID_CAPACITY
                    };
                    diffusivity[index] = if inside {
                        SOLID_DIFFUSIVITY
                    } else {
                        FLUID_DIFFUSIVITY
                    };
                    let value = if inside { HOT } else { AMBIENT };
                    field[index] = value;
                    cpu_field.set_value(x as usize, y as usize, z as usize, value);
                }
            }
        }
        Self {
            capacity,
            diffusivity,
            field,
            cpu_field,
        }
    }

    fn cpu_model(&self, grid: &CpuGrid3D) -> AdvectionDiffusion3D {
        let mut velocity = FaceVector3D::zero(grid);
        velocity.set_bounds(Bounds3D::neumann());
        let mut capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
        let mut diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, 0.0);
        let gpu_grid = Grid3D::new(grid.nx() as u32, grid.ny() as u32, grid.nz() as u32)
            .expect("matching grid");
        for z in 0..grid.nz() {
            for y in 0..grid.ny() {
                for x in 0..grid.nx() {
                    let index = gpu_grid.index(x as u32, y as u32, z as u32);
                    capacity.set_value(x, y, z, self.capacity[index]);
                    diffusivity.set_value(x, y, z, self.diffusivity[index]);
                }
            }
        }
        AdvectionDiffusion3D::from_fields(velocity, diffusivity)
            .with_capacity(capacity)
            .with_scheme(AdvectionScheme::SecondOrderUpwind)
            .with_time(TimeScheme::Heun)
            .with_bounds(Bounds3D::neumann())
    }
}

struct Options {
    sizes: Vec<u32>,
    steps: u32,
    repeat: u32,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            sizes: vec![64, 128],
            steps: 10,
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
