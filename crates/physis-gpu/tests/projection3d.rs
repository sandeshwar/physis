//! Agreement tests for the GPU 3D pressure projection.
//!
//! The device path is compared with `physis-discir`'s 3D child step
//! (`IncompressibleFlow3D::step`) on the same predicted staggered velocity:
//! the same masked seven-point Poisson operator, the same zero-mean gauge and
//! the same body-face velocity update. To isolate the projection from the
//! explicit momentum prediction, the predictor is scaled so small that the
//! advective and viscous increments vanish in `f64` relative to the velocity
//! itself; the pressure then still saturates the solve because the right-hand
//! side divides by the same step. Tests skip cleanly when no GPU adapter is
//! available.

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{AdvectionScheme, CflControl3D, FaceVector3D, Grid3D, Region3D, Scalar3D};
use physis_gpu::{
    Device, Grid3D as GpuGrid3D, PressureProjection3D, ProjectionBounds3D, ProjectionConfig3D,
};

/// One GPU test at a time: the Metal driver drops map callbacks when several
/// command streams wait on it at once, so tests share a lock rather than race.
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
    body: Option<Region3D>,
    body_mask: Option<Vec<bool>>,
    velocity: FaceVector3D,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
    velocity_z: Vec<f64>,
}

/// A body-in-fluid cube with a divergence-rich predictor that vanishes on the
/// walls and on every face touching the body.
fn body_fixture(n: u32) -> Fixture {
    let grid = Grid3D::cube(1.0, n as usize).expect("cpu grid");
    let body = Region3D::sphere(&grid, [0.5, 0.5, 0.5], 0.16);
    let count = n as usize;
    let mut body_mask = vec![false; count * count * count];
    for k in 0..count {
        for j in 0..count {
            for i in 0..count {
                body_mask[i + count * (j + count * k)] = body.contains(i, j, k);
            }
        }
    }
    build_fixture(grid, Some(body), Some(body_mask), FlowBounds3D::no_slip())
}

/// A periodic cube with no body.
fn periodic_fixture(n: u32) -> Fixture {
    let grid = Grid3D::cube(1.0, n as usize).expect("cpu grid");
    build_fixture(grid, None, None, FlowBounds3D::periodic())
}

fn build_fixture(
    grid: Grid3D,
    body: Option<Region3D>,
    body_mask: Option<Vec<bool>>,
    bounds: FlowBounds3D,
) -> Fixture {
    use std::f64::consts::PI;
    let n = grid.nx();
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let scale = 1.0e-10;
    let is_body =
        |i: usize, j: usize, k: usize| body.as_ref().is_some_and(|region| region.contains(i, j, k));
    let periodic_x = bounds.left == physis_discir::flow3d::FlowBc3D::Periodic;
    let periodic_y = bounds.bottom == physis_discir::flow3d::FlowBc3D::Periodic;
    let periodic_z = bounds.back == physis_discir::flow3d::FlowBc3D::Periodic;

    let mut ux = Scalar3D::x_face(grid.clone());
    let mut vy = Scalar3D::y_face(grid.clone());
    let mut wz = Scalar3D::z_face(grid.clone());
    let mut velocity_x = vec![0.0; (n + 1) * n * n];
    let mut velocity_y = vec![0.0; n * (n + 1) * n];
    let mut velocity_z = vec![0.0; n * n * (n + 1)];

    for k in 0..n {
        for j in 0..n {
            for i in 0..=n {
                let x = i as f64 * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * x).sin() * (PI * y).cos() * (PI * z).cos()
                    + 0.05 * (3.0 * PI * x).sin() * (y - 0.5);
                let wall = !periodic_x && (i == 0 || i == n);
                let west = !periodic_x && i > 0 && is_body(i - 1, j, k);
                let east = !periodic_x && i < n && is_body(i, j, k);
                let value = if wall || west || east {
                    0.0
                } else {
                    scale * raw
                };
                ux.set(i, j, k, [value]);
                velocity_x[i + (n + 1) * (j + n * k)] = value;
            }
        }
    }
    for k in 0..n {
        for j in 0..=n {
            for i in 0..n {
                let x = (i as f64 + 0.5) * dx;
                let y = j as f64 * dy;
                let z = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * x).cos() * (PI * y).sin() * (PI * z).cos()
                    + 0.05 * (x - 0.5) * (2.0 * PI * y).sin();
                let wall = !periodic_y && (j == 0 || j == n);
                let south = !periodic_y && j > 0 && is_body(i, j - 1, k);
                let north = !periodic_y && j < n && is_body(i, j, k);
                let value = if wall || south || north {
                    0.0
                } else {
                    scale * raw
                };
                vy.set(i, j, k, [value]);
                velocity_y[i + n * (j + (n + 1) * k)] = value;
            }
        }
    }
    for k in 0..=n {
        for j in 0..n {
            for i in 0..n {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = k as f64 * dz;
                let raw = 0.2 * (PI * x).cos() * (PI * y).cos() * (PI * z).sin()
                    + 0.03 * (PI * x).sin() * (y - 0.5) * (2.0 * PI * z).cos();
                let wall = !periodic_z && (k == 0 || k == n);
                let back = !periodic_z && k > 0 && is_body(i, j, k - 1);
                let front = !periodic_z && k < n && is_body(i, j, k);
                let value = if wall || back || front {
                    0.0
                } else {
                    scale * raw
                };
                wz.set(i, j, k, [value]);
                velocity_z[i + n * (j + n * k)] = value;
            }
        }
    }
    Fixture {
        grid,
        body,
        body_mask,
        velocity: FaceVector3D {
            x: ux,
            y: vy,
            z: wz,
        },
        velocity_x,
        velocity_y,
        velocity_z,
    }
}

fn check_against_cpu(
    device: &Device,
    fixture: &Fixture,
    bounds_gpu: ProjectionBounds3D,
    bounds_cpu: FlowBounds3D,
    dt: f64,
    tolerance: f64,
    label: &str,
) {
    let grid = &fixture.grid;
    let nx = grid.nx();
    let ny = grid.ny();
    let nz = grid.nz();

    let mut flow = IncompressibleFlow3D::new(
        grid.clone(),
        FlowConfig3D::new(0.0)
            .with_bounds(bounds_cpu)
            .with_advection(AdvectionScheme::Upwind)
            .with_pressure_tolerance(tolerance),
    )
    .expect("cpu flow");
    flow.set_velocity(fixture.velocity.clone());
    let step = flow
        .step(&CflControl3D::default(), dt, None, fixture.body.as_ref())
        .expect("cpu projection");

    let mut gpu = PressureProjection3D::new(
        device,
        GpuGrid3D::new(nx as u32, ny as u32, nz as u32).expect("gpu grid"),
        ProjectionConfig3D::new(grid.dx(), grid.dy(), grid.dz())
            .with_bounds(bounds_gpu)
            .with_tolerance(tolerance)
            .with_max_iterations(4000),
        fixture.body_mask.as_deref(),
    )
    .expect("gpu projection solver");
    let outcome = gpu
        .project(
            &fixture.velocity_x,
            &fixture.velocity_y,
            &fixture.velocity_z,
            dt,
            None,
        )
        .expect("gpu projection");

    let cpu_pressure = flow.pressure();
    let mut pressure_diff = 0.0_f64;
    let mut pressure_scale = 0.0_f64;
    for (i, j, k) in grid.iter_cells() {
        if fixture
            .body
            .as_ref()
            .is_some_and(|region| region.contains(i, j, k))
        {
            continue;
        }
        let cpu_value = cpu_pressure.value(i as isize, j as isize, k as isize);
        let gpu_value = outcome.pressure[i + nx * (j + ny * k)];
        pressure_diff = pressure_diff.max((gpu_value - cpu_value).abs());
        pressure_scale = pressure_scale.max(cpu_value.abs());
    }
    let pressure_relative = pressure_diff / pressure_scale.max(f64::MIN_POSITIVE);

    let cpu_velocity = flow.velocity();
    let mut velocity_diff = 0.0_f64;
    let mut velocity_scale = 0.0_f64;
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                let cpu_value = cpu_velocity.x.value(i as isize, j as isize, k as isize);
                let gpu_value = outcome.velocity_x[i + (nx + 1) * (j + ny * k)];
                velocity_diff = velocity_diff.max((gpu_value - cpu_value).abs());
                velocity_scale = velocity_scale.max(cpu_value.abs());
            }
        }
    }
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                let cpu_value = cpu_velocity.y.value(i as isize, j as isize, k as isize);
                let gpu_value = outcome.velocity_y[i + nx * (j + (ny + 1) * k)];
                velocity_diff = velocity_diff.max((gpu_value - cpu_value).abs());
                velocity_scale = velocity_scale.max(cpu_value.abs());
            }
        }
    }
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                let cpu_value = cpu_velocity.z.value(i as isize, j as isize, k as isize);
                let gpu_value = outcome.velocity_z[i + nx * (j + ny * k)];
                velocity_diff = velocity_diff.max((gpu_value - cpu_value).abs());
                velocity_scale = velocity_scale.max(cpu_value.abs());
            }
        }
    }
    let velocity_relative = velocity_diff / velocity_scale.max(f64::MIN_POSITIVE);

    let mut corrected_x = Scalar3D::x_face(grid.clone());
    let mut corrected_y = Scalar3D::y_face(grid.clone());
    let mut corrected_z = Scalar3D::z_face(grid.clone());
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..=nx {
                corrected_x.set(i, j, k, [outcome.velocity_x[i + (nx + 1) * (j + ny * k)]]);
            }
        }
    }
    for k in 0..nz {
        for j in 0..=ny {
            for i in 0..nx {
                corrected_y.set(i, j, k, [outcome.velocity_y[i + nx * (j + (ny + 1) * k)]]);
            }
        }
    }
    for k in 0..=nz {
        for j in 0..ny {
            for i in 0..nx {
                corrected_z.set(i, j, k, [outcome.velocity_z[i + nx * (j + ny * k)]]);
            }
        }
    }
    let divergence = FaceVector3D {
        x: corrected_x,
        y: corrected_y,
        z: corrected_z,
    }
    .divergence();
    let mut max_divergence = 0.0_f64;
    for (i, j, k) in grid.iter_cells() {
        if fixture
            .body
            .as_ref()
            .is_some_and(|region| region.contains(i, j, k))
        {
            continue;
        }
        max_divergence =
            max_divergence.max(divergence.value(i as isize, j as isize, k as isize).abs());
    }

    println!(
        "{label}: gpu {} iters / {} syncs ({:e} residual), cpu {} iters ({:e} residual)",
        outcome.iterations,
        outcome.host_syncs,
        outcome.residual,
        step.pressure_iterations,
        step.pressure_residual,
    );
    println!(
        "  pressure max rel diff {:e}, velocity max rel diff {:e}, max |div| {:e} 1/s",
        pressure_relative, velocity_relative, max_divergence
    );
    assert!(
        pressure_relative < 1.0e-8,
        "pressure relative difference {pressure_relative:e}"
    );
    assert!(
        velocity_relative < 1.0e-8,
        "velocity relative difference {velocity_relative:e}"
    );
    assert!(
        max_divergence < 1.0e-10,
        "post-projection divergence {max_divergence:e} 1/s"
    );
    assert!(
        outcome.residual <= tolerance * 1.01,
        "gpu residual {:e} above tolerance",
        outcome.residual
    );
}

#[test]
fn gpu_projection_matches_the_cpu_solver_on_a_body_in_fluid() {
    let Some((device, _guard)) =
        device_or_skip("gpu_projection_matches_the_cpu_solver_on_a_body_in_fluid")
    else {
        return;
    };
    let fixture = body_fixture(32);
    check_against_cpu(
        &device,
        &fixture,
        ProjectionBounds3D::no_slip(),
        FlowBounds3D::no_slip(),
        1.0e-10,
        1.0e-11,
        "body-in-fluid 32^3",
    );
}

#[test]
fn periodic_projection_matches_the_cpu_solver() {
    let Some((device, _guard)) = device_or_skip("periodic_projection_matches_the_cpu_solver")
    else {
        return;
    };
    let fixture = periodic_fixture(24);
    check_against_cpu(
        &device,
        &fixture,
        ProjectionBounds3D::periodic(),
        FlowBounds3D::periodic(),
        1.0e-10,
        1.0e-11,
        "periodic 24^3",
    );
}

#[test]
fn all_solid_projection3d_returns_zero_without_nan() {
    let Some((device, _guard)) = device_or_skip("all_solid_projection3d_returns_zero_without_nan")
    else {
        return;
    };
    let (nx, ny, nz) = (4_u32, 4_u32, 4_u32);
    let cells = (nx * ny * nz) as usize;
    let body = vec![true; cells];
    let mut gpu = PressureProjection3D::new(
        &device,
        GpuGrid3D::new(nx, ny, nz).unwrap(),
        ProjectionConfig3D::new(0.25, 0.25, 0.25),
        Some(&body),
    )
    .unwrap();
    assert_eq!(gpu.fluid_cells(), 0);
    let solved = gpu.solve(&vec![1.0; cells], None).unwrap();
    assert_eq!(solved.iterations, 0);
    assert_eq!(solved.residual, 0.0);
    assert!(solved.pressure.iter().all(|&p| p == 0.0));

    let vx = vec![0.5; (nx as usize + 1) * ny as usize * nz as usize];
    let vy = vec![-0.25; nx as usize * (ny as usize + 1) * nz as usize];
    let vz = vec![0.1; nx as usize * ny as usize * (nz as usize + 1)];
    let projected = gpu.project(&vx, &vy, &vz, 0.1, None).unwrap();
    assert_eq!(projected.iterations, 0);
    assert_eq!(projected.residual, 0.0);
    assert!(projected.pressure.iter().all(|&p| p == 0.0));
    assert!(projected.velocity_x.iter().all(|v| v.is_finite()));
    assert!(projected.velocity_y.iter().all(|v| v.is_finite()));
    assert!(projected.velocity_z.iter().all(|v| v.is_finite()));
}
