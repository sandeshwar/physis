//! Agreement between the host-upload and device-resident 3D coupled paths.
//!
//! The device-resident path hands the corrected staggered velocity from
//! `PressureProjection3D` to `DsTransportSolver3D` through a shared
//! `StaggeredVelocity3D` handle with no host round trip. This test drives the
//! same body-in-fluid cube through both paths and compares the corrected
//! velocity and the resulting temperature field. Tests skip cleanly when no
//! GPU adapter is available.

use std::f64::consts::PI;

use physis_gpu::{
    CoupledModel3D, Device, DsTransportSolver3D, Grid3D, PressureProjection3D, ProjectionBounds3D,
    ProjectionConfig3D,
};

const DT: f64 = 1.0e-10;
const SCALE: f64 = 1.0e-10;
const TOLERANCE: f64 = 1.0e-11;
const MAX_ITERATIONS: usize = 25_000;
const STEPS: usize = 3;

fn device_or_skip(test: &str) -> Option<(Device, std::sync::MutexGuard<'static, ()>)> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match Device::new().and_then(|device| {
        PressureProjection3D::check_limits(&device)?;
        Ok(device)
    }) {
        Ok(device) => Some((device, guard)),
        Err(err) => {
            eprintln!("skipping {test}: no usable GPU adapter ({err})");
            None
        }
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
    let cx = 0.5_f64;
    let in_body = |i: usize, j: usize, k: usize| {
        let x = (i as f64 + 0.5) * dx - cx;
        let y = (j as f64 + 0.5) * dx - cx;
        let z = (k as f64 + 0.5) * dx - cx;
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

fn scaled(fixture: &Fixture, step: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let factor = 1.0 + 1.0e-4 * (step as f64 + 1.0);
    (
        fixture.velocity_x.iter().map(|v| v * factor).collect(),
        fixture.velocity_y.iter().map(|v| v * factor).collect(),
        fixture.velocity_z.iter().map(|v| v * factor).collect(),
    )
}

fn max_relative(actual: &[f64], expected: &[f64]) -> f64 {
    actual
        .iter()
        .zip(expected)
        .map(|(a, e)| (a - e).abs() / a.abs().max(e.abs()).max(1.0))
        .fold(0.0_f64, f64::max)
}

#[test]
fn resident_velocity_matches_host_upload_path() {
    let Some((device, _guard)) = device_or_skip("projection3d_resident") else {
        return;
    };
    let fixture = fixture(16);
    let model = model(&fixture);

    // Host-upload path: projection reads the corrected faces back and
    // update_velocity re-uploads them.
    let mut host_projection = projection(&device, &fixture).expect("projection");
    let mut host_transport =
        DsTransportSolver3D::new_coupled(&device, fixture.grid, model.clone()).expect("transport");
    host_transport
        .upload_state(&fixture.temperature)
        .expect("state");
    let mut host_warm: Option<Vec<f64>> = None;
    let mut host_last = None;
    let thermal_dt = 0.25 / (6.0 * 1.0e-3 * 256.0);
    for step in 0..STEPS {
        let (vx, vy, vz) = scaled(&fixture, step);
        let outcome = host_projection
            .project(&vx, &vy, &vz, DT, host_warm.as_deref())
            .expect("host projection");
        host_transport
            .update_velocity(
                &outcome.velocity_x,
                &outcome.velocity_y,
                &outcome.velocity_z,
            )
            .expect("host update_velocity");
        host_transport.step(thermal_dt).expect("host step");
        host_warm = Some(outcome.pressure.clone());
        host_last = Some(outcome);
    }
    let host_temperature = host_transport.read_f64().expect("host read");
    let host_velocity = host_last.expect("at least one step");

    // Device-resident path: the transport kernel binds the projection's
    // velocity buffers directly and the projection overwrites them in place.
    let mut shared_projection = projection(&device, &fixture).expect("projection");
    let shared_velocity = shared_projection.velocity();
    let mut shared_transport = DsTransportSolver3D::new_coupled_with_velocity(
        &device,
        fixture.grid,
        model,
        shared_velocity.clone(),
    )
    .expect("shared transport");
    shared_transport
        .upload_state(&fixture.temperature)
        .expect("state");
    let mut shared_warm: Option<Vec<f64>> = None;
    for step in 0..STEPS {
        // The queued thermal step must execute against the velocity it was
        // recorded with before the projection overwrites the shared buffers.
        shared_transport.flush_steps().expect("flush");
        let (vx, vy, vz) = scaled(&fixture, step);
        let solution = shared_projection
            .project_resident(&vx, &vy, &vz, DT, shared_warm.as_deref())
            .expect("resident projection");
        shared_transport.step(thermal_dt).expect("shared step");
        shared_warm = Some(solution.pressure);
    }
    let shared_temperature = shared_transport.read_f64().expect("shared read");
    let (shared_x, shared_y, shared_z) = shared_velocity.read_host(&device).expect("velocity read");

    let velocity_diff = max_relative(&shared_x, &host_velocity.velocity_x)
        .max(max_relative(&shared_y, &host_velocity.velocity_y))
        .max(max_relative(&shared_z, &host_velocity.velocity_z));
    let temperature_diff = max_relative(&shared_temperature, &host_temperature);
    println!("velocity max relative difference: {velocity_diff:.3e}");
    println!("temperature max relative difference: {temperature_diff:.3e}");
    assert!(
        velocity_diff <= 1.0e-14,
        "resident velocity differs from host upload: {velocity_diff:.3e}"
    );
    assert!(
        temperature_diff <= 1.0e-14,
        "resident temperature differs from host upload: {temperature_diff:.3e}"
    );
}
