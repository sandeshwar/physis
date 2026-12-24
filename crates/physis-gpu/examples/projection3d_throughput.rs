//! Measures the 3D device pressure projection inside a coupled step: a
//! Jacobi-PCG projection over a body-in-fluid mask (plus the staggered
//! velocity update) followed by the 3D double-single thermal transport step.
//!
//! It also reports the cold-solve iteration count next to `flow3d`'s CPU
//! projection on the same predictor, and the mean warm-started iterations per
//! coupled step.
//!
//! ```text
//! cargo run --release -p physis-gpu --example projection3d_throughput -- \
//!     --sizes 32,64 --steps 5 --repeat 3
//! cargo run --release -p physis-gpu --example projection3d_throughput -- \
//!     --sizes 32,64 --steps 5 --repeat 3 --jacobi
//! ```

use std::error::Error;
use std::time::Instant;

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{AdvectionScheme, CflControl3D, FaceVector3D, Grid3D, Region3D, Scalar3D};
use physis_gpu::{
    Device, DsTransportSolver3D, Grid3D as GpuGrid3D, PressureProjection3D, ProjectionBounds3D,
    ProjectionConfig3D, TransportModel3D,
};

const DT: f64 = 1.0e-10;
const SCALE: f64 = 1.0e-10;
const TOLERANCE: f64 = 1.0e-11;
const MAX_ITERATIONS: usize = 25_000;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu 3D pressure projection: coupled step");
    println!("  adapter: {}", device.info().name);
    println!("  backend: {}", device.info().backend);

    for &n in &options.sizes {
        let fixture = fixture(n);
        let cells = f64::from(n) * f64::from(n) * f64::from(n);

        let cpu = cpu_iters(&fixture)?;
        let gpu = build_projection(&device, &fixture, !options.jacobi)?;
        let cold = {
            let mut gpu = gpu;
            let start = Instant::now();
            let outcome = gpu.project(
                &fixture.velocity_x,
                &fixture.velocity_y,
                &fixture.velocity_z,
                DT,
                None,
            )?;
            (outcome.iterations, start.elapsed().as_secs_f64())
        };
        let (cold_iters, cold_seconds) = cold;
        let solver_name = if options.jacobi { "Jacobi" } else { "V-cycle" };

        let mut best = f64::INFINITY;
        let mut best_run = None;
        for _ in 0..options.repeat {
            let run = measure(
                &device,
                &fixture,
                options.steps,
                options.thermal,
                !options.jacobi,
            )?;
            if run.total < best {
                best = run.total;
                best_run = Some(run);
            }
        }
        let run = best_run.expect("at least one repeat");
        let steps = f64::from(options.steps);
        println!("\n  === {n}^3 ({} cells) ===", n * n * n);
        println!(
            "  cold solve: gpu ({solver_name}) {} iters in {:.1} ms, cpu (IC(0)) {}",
            cold_iters,
            cold_seconds * 1.0e3,
            cpu
        );
        println!(
            "  warm coupled step: {:.6} s total  ({:.3e} cells/s)  mean {:.1} iters, {:.1} syncs/step",
            run.total,
            cells * steps / run.total,
            run.iterations as f64 / steps,
            run.host_syncs as f64 / steps,
        );
        println!(
            "    projection {:.6} s ({:.3e} cells/s)  thermal {:.6} s  upload/readback {:.6} s",
            run.projection,
            cells * steps / run.projection,
            run.thermal,
            run.transfer,
        );
    }
    Ok(())
}

#[derive(Clone)]
struct Options {
    sizes: Vec<u32>,
    steps: u32,
    repeat: u32,
    thermal: bool,
    jacobi: bool,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            sizes: vec![32, 64],
            steps: 5,
            repeat: 3,
            thermal: true,
            jacobi: false,
        };
        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--sizes" => {
                    let raw = value()?;
                    options.sizes = raw
                        .split(',')
                        .map(|part| part.parse::<u32>())
                        .collect::<Result<_, _>>()
                        .map_err(|_| "bad --sizes".to_owned())?;
                }
                "--steps" => {
                    options.steps = value()?.parse().map_err(|_| "bad --steps".to_owned())?;
                }
                "--repeat" => {
                    options.repeat = value()?.parse().map_err(|_| "bad --repeat".to_owned())?;
                }
                "--no-thermal" => options.thermal = false,
                "--jacobi" => options.jacobi = true,
                other => return Err(format!("unknown option {other}")),
            }
        }
        Ok(options)
    }
}

struct Fixture {
    n: u32,
    grid: Grid3D,
    gpu_grid: GpuGrid3D,
    body: Region3D,
    body_mask: Vec<bool>,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
    velocity_z: Vec<f64>,
    capacity: Vec<f64>,
    diffusivity: Vec<f64>,
    temperature: Vec<f64>,
}

fn fixture(n: u32) -> Fixture {
    use std::f64::consts::PI;
    let count = n as usize;
    let grid = Grid3D::cube(1.0, count).expect("cpu grid");
    let gpu_grid = GpuGrid3D::cube(n).expect("gpu grid");
    let body = Region3D::sphere(&grid, [0.5, 0.5, 0.5], 0.16);
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let mut body_mask = vec![false; count * count * count];
    for k in 0..count {
        for j in 0..count {
            for i in 0..count {
                body_mask[i + count * (j + count * k)] = body.contains(i, j, k);
            }
        }
    }
    let mut velocity_x = vec![0.0; (count + 1) * count * count];
    let mut velocity_y = vec![0.0; count * (count + 1) * count];
    let mut velocity_z = vec![0.0; count * count * (count + 1)];
    for k in 0..count {
        for j in 0..count {
            for i in 0..=count {
                let x = i as f64 * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * x).sin() * (PI * y).cos() * (PI * z).cos()
                    + 0.05 * (3.0 * PI * x).sin() * (y - 0.5);
                let wall = i == 0 || i == count;
                let west = i > 0 && body.contains(i - 1, j, k);
                let east = i < count && body.contains(i, j, k);
                let value = if wall || west || east {
                    0.0
                } else {
                    SCALE * raw
                };
                velocity_x[i + (count + 1) * (j + count * k)] = value;
            }
        }
    }
    for k in 0..count {
        for j in 0..=count {
            for i in 0..count {
                let x = (i as f64 + 0.5) * dx;
                let y = j as f64 * dy;
                let z = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * x).cos() * (PI * y).sin() * (PI * z).cos()
                    + 0.05 * (x - 0.5) * (2.0 * PI * y).sin();
                let wall = j == 0 || j == count;
                let south = j > 0 && body.contains(i, j - 1, k);
                let north = j < count && body.contains(i, j, k);
                let value = if wall || south || north {
                    0.0
                } else {
                    SCALE * raw
                };
                velocity_y[i + count * (j + (count + 1) * k)] = value;
            }
        }
    }
    for k in 0..=count {
        for j in 0..count {
            for i in 0..count {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = k as f64 * dz;
                let raw = 0.2 * (PI * x).cos() * (PI * y).cos() * (PI * z).sin()
                    + 0.03 * (PI * x).sin() * (y - 0.5) * (2.0 * PI * z).cos();
                let wall = k == 0 || k == count;
                let back = k > 0 && body.contains(i, j, k - 1);
                let front = k < count && body.contains(i, j, k);
                let value = if wall || back || front {
                    0.0
                } else {
                    SCALE * raw
                };
                velocity_z[i + count * (j + count * k)] = value;
            }
        }
    }

    let mut capacity = vec![0.0; gpu_grid.len()];
    let mut diffusivity = vec![0.0; gpu_grid.len()];
    let mut temperature = vec![0.0; gpu_grid.len()];
    for k in 0..count {
        for j in 0..count {
            for i in 0..count {
                let index = gpu_grid.index(i as u32, j as u32, k as u32);
                let [x, y, z] = grid.cell_center(i, j, k);
                capacity[index] = 4.0e6;
                diffusivity[index] = 1.0e-3;
                let dx = x - 0.5;
                let dy = y - 0.5;
                let dz = z - 0.5;
                temperature[index] = 293.0 + 250.0 * (-(dx * dx + dy * dy + dz * dz) / 0.02).exp();
            }
        }
    }
    Fixture {
        n,
        grid,
        gpu_grid,
        body,
        body_mask,
        velocity_x,
        velocity_y,
        velocity_z,
        capacity,
        diffusivity,
        temperature,
    }
}

fn build_projection<'a>(
    device: &'a Device,
    fixture: &Fixture,
    coarse: bool,
) -> Result<PressureProjection3D<'a>, Box<dyn Error>> {
    Ok(PressureProjection3D::new(
        device,
        fixture.gpu_grid,
        ProjectionConfig3D::new(fixture.grid.dx(), fixture.grid.dy(), fixture.grid.dz())
            .with_bounds(ProjectionBounds3D::no_slip())
            .with_tolerance(TOLERANCE)
            .with_max_iterations(MAX_ITERATIONS)
            .with_checkpoint(64)
            .with_coarse_correction(coarse),
        Some(&fixture.body_mask),
    )?)
}

/// Cold-solve iteration count of `flow3d`'s CPU projection on the same
/// predictor. The predictor is `1e-10`-scaled so its explicit momentum update
/// rounds away, leaving the projection alone.
fn cpu_iters(fixture: &Fixture) -> Result<usize, Box<dyn Error>> {
    let n = fixture.n as usize;
    let mut ux = Scalar3D::x_face(fixture.grid.clone());
    let mut vy = Scalar3D::y_face(fixture.grid.clone());
    let mut wz = Scalar3D::z_face(fixture.grid.clone());
    for k in 0..n {
        for j in 0..n {
            for i in 0..=n {
                ux.set(i, j, k, [fixture.velocity_x[i + (n + 1) * (j + n * k)]]);
            }
        }
    }
    for k in 0..n {
        for j in 0..=n {
            for i in 0..n {
                vy.set(i, j, k, [fixture.velocity_y[i + n * (j + (n + 1) * k)]]);
            }
        }
    }
    for k in 0..=n {
        for j in 0..n {
            for i in 0..n {
                wz.set(i, j, k, [fixture.velocity_z[i + n * (j + n * k)]]);
            }
        }
    }
    let mut flow = IncompressibleFlow3D::new(
        fixture.grid.clone(),
        FlowConfig3D::new(0.0)
            .with_bounds(FlowBounds3D::no_slip())
            .with_advection(AdvectionScheme::Upwind)
            .with_pressure_tolerance(TOLERANCE),
    )?;
    flow.set_velocity(FaceVector3D {
        x: ux,
        y: vy,
        z: wz,
    });
    let step = flow.step(&CflControl3D::default(), DT, None, Some(&fixture.body))?;
    Ok(step.pressure_iterations)
}

struct Run {
    total: f64,
    projection: f64,
    thermal: f64,
    transfer: f64,
    iterations: usize,
    host_syncs: usize,
}

fn measure(
    device: &Device,
    fixture: &Fixture,
    steps: u32,
    thermal: bool,
    coarse: bool,
) -> Result<Run, Box<dyn Error>> {
    let mut projection = build_projection(device, fixture, coarse)?;
    let mut transport = if thermal {
        let model = TransportModel3D::new(
            fixture.grid.dx(),
            fixture.grid.dy(),
            fixture.grid.dz(),
            [0.0, 0.0, 0.0],
            fixture.capacity.clone(),
            fixture.diffusivity.clone(),
            0.5,
        );
        let mut solver = DsTransportSolver3D::new(device, fixture.gpu_grid, model)?;
        solver.upload_state(&fixture.temperature)?;
        Some(solver)
    } else {
        None
    };
    let thermal_dt = transport
        .as_ref()
        .map_or(1.0e-3, |solver| solver.stable_dt().min(1.0e-2));

    let start = Instant::now();
    let mut warm: Option<Vec<f64>> = None;
    let mut projection_seconds = 0.0;
    let mut thermal_seconds = 0.0;
    let mut iterations = 0usize;
    let mut host_syncs = 0usize;
    for step in 0..steps {
        // A small per-step change in the predictor so the warm-started solve
        // has work to do, as a time-stepping momentum predictor would.
        let scale = 1.0 + 1.0e-4 * f64::from(step + 1);
        let vx: Vec<f64> = fixture.velocity_x.iter().map(|v| v * scale).collect();
        let vy: Vec<f64> = fixture.velocity_y.iter().map(|v| v * scale).collect();
        let vz: Vec<f64> = fixture.velocity_z.iter().map(|v| v * scale).collect();
        let before = Instant::now();
        let outcome = projection.project(&vx, &vy, &vz, DT, warm.as_deref())?;
        projection_seconds += before.elapsed().as_secs_f64();
        iterations += outcome.iterations;
        host_syncs += outcome.host_syncs;
        warm = Some(outcome.pressure);
        if let Some(solver) = &mut transport {
            let before = Instant::now();
            solver.step(thermal_dt)?;
            thermal_seconds += before.elapsed().as_secs_f64();
        }
    }
    let transfer_start = Instant::now();
    if let Some(solver) = &mut transport {
        let _ = solver.read_f64()?;
    }
    let transfer = transfer_start.elapsed().as_secs_f64();
    Ok(Run {
        total: start.elapsed().as_secs_f64(),
        projection: projection_seconds,
        thermal: thermal_seconds,
        transfer,
        iterations,
        host_syncs,
    })
}
