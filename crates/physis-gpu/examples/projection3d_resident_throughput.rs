//! Measures the 3D coupled step before and after keeping the corrected
//! staggered velocity on the device.
//!
//! "Before" runs the host-upload path: `PressureProjection3D::project` copies
//! the corrected faces back to the host and `DsTransportSolver3D::update_velocity`
//! uploads them to the transport solver. "After" builds the coupled solver
//! with `new_coupled_with_velocity` on the projection's `StaggeredVelocity3D`
//! handle, so `project_resident` leaves the corrected faces in place.
//!
//! ```text
//! cargo run --release -p physis-gpu --example projection3d_resident_throughput -- \
//!     --sizes 32,64 --steps 5 --repeat 3
//! ```

use std::error::Error;
use std::f64::consts::PI;
use std::time::Instant;

use physis_gpu::{
    CoupledModel3D, Device, DsTransportSolver3D, FaceVelocityHost3D, Grid3D, PressureProjection3D,
    ProjectionBounds3D, ProjectionConfig3D,
};

const DT: f64 = 1.0e-10;
const SCALE: f64 = 1.0e-10;
const TOLERANCE: f64 = 1.0e-11;
const MAX_ITERATIONS: usize = 25_000;
const THERMAL_DT: f64 = 1.0e-2;

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu 3D coupled step: host upload vs device-resident velocity");
    println!("  adapter: {}", device.info().name);
    println!("  backend: {}", device.info().backend);

    for &n in &options.sizes {
        run_size(&device, n, &options)?;
    }
    Ok(())
}

#[derive(Clone)]
struct Options {
    sizes: Vec<u32>,
    steps: u32,
    repeat: u32,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            sizes: vec![32, 64],
            steps: 5,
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

struct Fixture {
    grid: Grid3D,
    body_mask: Vec<bool>,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
    velocity_z: Vec<f64>,
    capacity: Vec<f64>,
    diffusivity: Vec<f64>,
    temperature: Vec<f64>,
}

fn fixture(n: u32) -> Fixture {
    let count = n as usize;
    let grid = Grid3D::cube(n).expect("gpu grid");
    let dx = 1.0 / f64::from(n);
    let in_body = |i: usize, j: usize, k: usize| {
        let x = (i as f64 + 0.5) * dx - 0.5;
        let y = (j as f64 + 0.5) * dx - 0.5;
        let z = (k as f64 + 0.5) * dx - 0.5;
        (x * x + y * y + z * z).sqrt() <= 0.16
    };
    let mut body_mask = vec![false; count * count * count];
    for k in 0..count {
        for j in 0..count {
            for i in 0..count {
                body_mask[i + count * (j + count * k)] = in_body(i, j, k);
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
                let y = (j as f64 + 0.5) * dx;
                let z = (k as f64 + 0.5) * dx;
                let raw = 0.2 * (PI * x).sin() * (PI * y).cos() * (PI * z).cos()
                    + 0.05 * (3.0 * PI * x).sin() * (y - 0.5);
                let wall = i == 0 || i == count;
                let west = i > 0 && in_body(i - 1, j, k);
                let east = i < count && in_body(i, j, k);
                velocity_x[i + (count + 1) * (j + count * k)] = if wall || west || east {
                    0.0
                } else {
                    SCALE * raw
                };
            }
        }
    }
    for k in 0..count {
        for j in 0..=count {
            for i in 0..count {
                let x = (i as f64 + 0.5) * dx;
                let y = j as f64 * dx;
                let z = (k as f64 + 0.5) * dx;
                let raw = 0.2 * (PI * x).cos() * (PI * y).sin() * (PI * z).cos()
                    + 0.05 * (x - 0.5) * (2.0 * PI * y).sin();
                let wall = j == 0 || j == count;
                let south = j > 0 && in_body(i, j - 1, k);
                let north = j < count && in_body(i, j, k);
                velocity_y[i + count * (j + (count + 1) * k)] = if wall || south || north {
                    0.0
                } else {
                    SCALE * raw
                };
            }
        }
    }
    for k in 0..=count {
        for j in 0..count {
            for i in 0..count {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dx;
                let z = k as f64 * dx;
                let raw = 0.2 * (PI * x).cos() * (PI * y).cos() * (PI * z).sin()
                    + 0.03 * (PI * x).sin() * (y - 0.5) * (2.0 * PI * z).cos();
                let wall = k == 0 || k == count;
                let back = k > 0 && in_body(i, j, k - 1);
                let front = k < count && in_body(i, j, k);
                velocity_z[i + count * (j + count * k)] = if wall || back || front {
                    0.0
                } else {
                    SCALE * raw
                };
            }
        }
    }
    let mut capacity = vec![0.0; grid.len()];
    let mut diffusivity = vec![0.0; grid.len()];
    let mut temperature = vec![0.0; grid.len()];
    for k in 0..count {
        for j in 0..count {
            for i in 0..count {
                let index = grid.index(i as u32, j as u32, k as u32);
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dx;
                let z = (k as f64 + 0.5) * dx;
                capacity[index] = 4.0e6;
                diffusivity[index] = 1.0e-3;
                temperature[index] = 293.0
                    + 250.0
                        * (-((x - 0.5).powi(2) + (y - 0.5).powi(2) + (z - 0.5).powi(2)) / 0.02)
                            .exp();
            }
        }
    }
    Fixture {
        grid,
        body_mask,
        velocity_x,
        velocity_y,
        velocity_z,
        capacity,
        diffusivity,
        temperature,
    }
}

fn model(fixture: &Fixture) -> CoupledModel3D {
    CoupledModel3D::new(
        1.0 / f64::from(fixture.grid.nx()),
        1.0 / f64::from(fixture.grid.ny()),
        1.0 / f64::from(fixture.grid.nz()),
        fixture.velocity_x.clone(),
        fixture.velocity_y.clone(),
        fixture.velocity_z.clone(),
        fixture.capacity.clone(),
        fixture.diffusivity.clone(),
        0.5,
    )
}

fn projection<'a>(
    device: &'a Device,
    fixture: &Fixture,
) -> Result<PressureProjection3D<'a>, physis_gpu::GpuError> {
    let dx = 1.0 / f64::from(fixture.grid.nx());
    PressureProjection3D::new(
        device,
        fixture.grid,
        ProjectionConfig3D::new(dx, dx, dx)
            .with_bounds(ProjectionBounds3D::no_slip())
            .with_tolerance(TOLERANCE)
            .with_max_iterations(MAX_ITERATIONS)
            .with_checkpoint(64),
        Some(&fixture.body_mask),
    )
}

fn scaled(fixture: &Fixture, step: u32) -> FaceVelocityHost3D {
    let factor = 1.0 + 1.0e-4 * f64::from(step + 1);
    (
        fixture.velocity_x.iter().map(|v| v * factor).collect(),
        fixture.velocity_y.iter().map(|v| v * factor).collect(),
        fixture.velocity_z.iter().map(|v| v * factor).collect(),
    )
}

struct Run {
    total: f64,
    projection: f64,
    transfer: f64,
    thermal: f64,
    iterations: usize,
    host_syncs: usize,
    temperature: Vec<f64>,
    velocity: FaceVelocityHost3D,
}

fn measure_host(device: &Device, fixture: &Fixture, steps: u32) -> Result<Run, Box<dyn Error>> {
    let mut projection = projection(device, fixture)?;
    let mut transport = DsTransportSolver3D::new_coupled(device, fixture.grid, model(fixture))?;
    transport.upload_state(&fixture.temperature)?;
    let mut warm: Option<Vec<f64>> = None;
    let mut last = None;
    let started = Instant::now();
    let mut projection_seconds = 0.0;
    let mut transfer_seconds = 0.0;
    let mut thermal_seconds = 0.0;
    let mut iterations = 0usize;
    let mut host_syncs = 0usize;
    for step in 0..steps {
        let (vx, vy, vz) = scaled(fixture, step);
        let before = Instant::now();
        let outcome = projection.project(&vx, &vy, &vz, DT, warm.as_deref())?;
        projection_seconds += before.elapsed().as_secs_f64();
        iterations += outcome.iterations;
        host_syncs += outcome.host_syncs;
        warm = Some(outcome.pressure.clone());
        let before = Instant::now();
        transport.update_velocity(
            &outcome.velocity_x,
            &outcome.velocity_y,
            &outcome.velocity_z,
        )?;
        transfer_seconds += before.elapsed().as_secs_f64();
        let before = Instant::now();
        transport.step(THERMAL_DT)?;
        thermal_seconds += before.elapsed().as_secs_f64();
        last = Some(outcome);
    }
    let temperature = transport.read_f64()?;
    let total = started.elapsed().as_secs_f64();
    let last = last.expect("at least one step");
    Ok(Run {
        total,
        projection: projection_seconds,
        transfer: transfer_seconds,
        thermal: thermal_seconds,
        iterations,
        host_syncs,
        temperature,
        velocity: (last.velocity_x, last.velocity_y, last.velocity_z),
    })
}

fn measure_resident(device: &Device, fixture: &Fixture, steps: u32) -> Result<Run, Box<dyn Error>> {
    let mut projection = projection(device, fixture)?;
    let shared = projection.velocity();
    let mut transport = DsTransportSolver3D::new_coupled_with_velocity(
        device,
        fixture.grid,
        model(fixture),
        shared.clone(),
    )?;
    transport.upload_state(&fixture.temperature)?;
    let mut warm: Option<Vec<f64>> = None;
    let started = Instant::now();
    let mut projection_seconds = 0.0;
    let mut thermal_seconds = 0.0;
    let mut iterations = 0usize;
    let mut host_syncs = 0usize;
    for step in 0..steps {
        // The previous thermal step must execute before the projection
        // overwrites the shared velocity buffers.
        transport.flush_steps()?;
        let (vx, vy, vz) = scaled(fixture, step);
        let before = Instant::now();
        let solution = projection.project_resident(&vx, &vy, &vz, DT, warm.as_deref())?;
        projection_seconds += before.elapsed().as_secs_f64();
        iterations += solution.iterations;
        host_syncs += solution.host_syncs;
        warm = Some(solution.pressure);
        let before = Instant::now();
        transport.step(THERMAL_DT)?;
        thermal_seconds += before.elapsed().as_secs_f64();
    }
    let temperature = transport.read_f64()?;
    let total = started.elapsed().as_secs_f64();
    let velocity = shared.read_host(device)?;
    Ok(Run {
        total,
        projection: projection_seconds,
        transfer: 0.0,
        thermal: thermal_seconds,
        iterations,
        host_syncs,
        temperature,
        velocity,
    })
}

fn max_relative(actual: &[f64], expected: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs() / a.abs().max(e.abs()).max(1.0))
        .fold(0.0_f64, f64::max)
}

fn run_size(device: &Device, n: u32, options: &Options) -> Result<(), Box<dyn Error>> {
    let fixture = fixture(n);
    let cells = f64::from(n) * f64::from(n) * f64::from(n);
    let steps = f64::from(options.steps);

    let mut host_best: Option<Run> = None;
    let mut resident_best: Option<Run> = None;
    for _ in 0..options.repeat {
        let host = measure_host(device, &fixture, options.steps)?;
        if host_best
            .as_ref()
            .is_none_or(|best| host.total < best.total)
        {
            host_best = Some(host);
        }
        let resident = measure_resident(device, &fixture, options.steps)?;
        if resident_best
            .as_ref()
            .is_none_or(|best| resident.total < best.total)
        {
            resident_best = Some(resident);
        }
    }
    let host = host_best.expect("at least one repeat");
    let resident = resident_best.expect("at least one repeat");

    println!(
        "\n  === {n}^3 ({} cells, {} steps) ===",
        n * n * n,
        options.steps
    );
    for (label, run) in [
        ("before (host upload)", &host),
        ("after (device shared)", &resident),
    ] {
        let transfer = if run.transfer > 0.0 {
            format!("{:.6} s", run.transfer)
        } else {
            "0 s (no upload)".to_owned()
        };
        println!(
            "  {label}: {:.6} s total ({:.3e} cells/s)  projection {:.6} s  transfer {transfer}  thermal {:.6} s",
            run.total,
            cells * steps / run.total,
            run.projection,
            run.thermal,
        );
        println!(
            "    mean {:.1} iterations, {:.1} syncs/step",
            run.iterations as f64 / steps,
            run.host_syncs as f64 / steps,
        );
    }
    println!(
        "  speed-up: {:.3}x; total saved {:.6} s ({:.3} ms/step)",
        host.total / resident.total,
        host.total - resident.total,
        (host.total - resident.total) * 1.0e3 / steps,
    );
    let velocity_diff = max_relative(&resident.velocity.0, &host.velocity.0)
        .max(max_relative(&resident.velocity.1, &host.velocity.1))
        .max(max_relative(&resident.velocity.2, &host.velocity.2));
    let temperature_diff = max_relative(&resident.temperature, &host.temperature);
    println!(
        "  agreement: velocity {velocity_diff:.3e} max relative, temperature {temperature_diff:.3e} max relative"
    );
    Ok(())
}
