//! Agreement tests for the GPU pressure projection.
//!
//! The device path is compared with `physis-discir`'s `flow::project_velocity`
//! on the same predicted staggered velocity: the same masked five-point
//! Poisson operator, the same zero-mean gauge and the same body-face velocity
//! update. Tests skip cleanly when no GPU adapter is available.

use physis_discir::flow::{FlowBounds, project_velocity};
use physis_discir::{FaceVector2D, Grid2D, Region, Scalar2D};
use physis_gpu::{Device, Grid, PressureProjection, ProjectionBounds, ProjectionConfig};

/// One GPU test at a time: the Metal driver drops map callbacks when several
/// command streams wait on it at once, so tests share a lock rather than race.
fn device_or_skip(test: &str) -> Option<(Device, std::sync::MutexGuard<'static, ()>)> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match Device::new().and_then(|device| {
        PressureProjection::check_limits(&device)?;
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
    grid: Grid2D,
    body: Region,
    body_mask: Vec<bool>,
    velocity: FaceVector2D,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
}

/// A body-in-fluid grid with a quadratic-ish (not divergence-free) predictor
/// that vanishes on the walls and on every face touching the body.
fn fixture(nx: u32) -> Fixture {
    let grid = Grid2D::square(1.0, nx as usize).expect("cpu grid");
    let body = Region::disk(&grid, [0.5, 0.5], 0.14);
    let dx = grid.dx();
    let dy = grid.dy();
    let n = nx as usize;
    let mut body_mask = vec![false; n * n];
    for j in 0..n {
        for i in 0..n {
            body_mask[j * n + i] = body.contains(i, j);
        }
    }

    let mut ux = Scalar2D::x_face(grid.clone());
    let mut vy = Scalar2D::y_face(grid.clone());
    let mut velocity_x = vec![0.0; (n + 1) * n];
    let mut velocity_y = vec![0.0; n * (n + 1)];
    for j in 0..n {
        for i in 0..=n {
            let x = i as f64 * dx;
            let y = (j as f64 + 0.5) * dy;
            // A predictor with both a solenoidal and a compressive part.
            let value = 0.2 * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos()
                + 0.05 * (3.0 * std::f64::consts::PI * x).sin() * (y - 0.5);
            let wall = i == 0 || i == n;
            let west = i > 0 && body.contains(i - 1, j);
            let east = i < n && body.contains(i, j);
            let value = if wall || west || east { 0.0 } else { value };
            ux.set(i, j, [value]);
            velocity_x[j * (n + 1) + i] = value;
        }
    }
    for j in 0..=n {
        for i in 0..n {
            let x = (i as f64 + 0.5) * dx;
            let y = j as f64 * dy;
            let value = 0.2 * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin()
                + 0.05 * (x - 0.5) * (2.0 * std::f64::consts::PI * y).sin();
            let wall = j == 0 || j == n;
            let south = j > 0 && body.contains(i, j - 1);
            let north = j < n && body.contains(i, j);
            let value = if wall || south || north { 0.0 } else { value };
            vy.set(i, j, [value]);
            velocity_y[j * n + i] = value;
        }
    }
    Fixture {
        grid,
        body,
        body_mask,
        velocity: FaceVector2D { x: ux, y: vy },
        velocity_x,
        velocity_y,
    }
}

#[test]
fn gpu_projection_matches_the_cpu_solver() {
    let Some((device, _guard)) = device_or_skip("gpu_projection_matches_the_cpu_solver") else {
        return;
    };
    let fixture = fixture(64);
    let nx = fixture.grid.nx();
    let ny = fixture.grid.ny();
    let dt = 1.0e-3;
    let tolerance = 1.0e-11;

    let cpu = project_velocity(
        &fixture.velocity,
        dt,
        FlowBounds::no_slip(),
        Some(&fixture.body),
        tolerance,
        4000,
        None,
    )
    .expect("cpu projection");

    let mut gpu = PressureProjection::new(
        &device,
        Grid::new(64, 64).expect("gpu grid"),
        ProjectionConfig::new(fixture.grid.dx(), fixture.grid.dy())
            .with_bounds(ProjectionBounds::no_slip())
            .with_tolerance(tolerance)
            .with_max_iterations(4000),
        Some(&fixture.body_mask),
    )
    .expect("gpu projection solver");
    let outcome = gpu
        .project(&fixture.velocity_x, &fixture.velocity_y, dt, None)
        .expect("gpu projection");

    // Pressure: same zero-mean gauge, so the fields agree cell by cell.
    let mut pressure_diff = 0.0_f64;
    let mut pressure_scale = 0.0_f64;
    for j in 0..ny {
        for i in 0..nx {
            if fixture.body.contains(i, j) {
                continue;
            }
            let cpu_value = cpu.pressure.value(i as isize, j as isize);
            let gpu_value = outcome.pressure[j * nx + i];
            pressure_diff = pressure_diff.max((gpu_value - cpu_value).abs());
            pressure_scale = pressure_scale.max(cpu_value.abs());
        }
    }
    let pressure_relative = pressure_diff / pressure_scale.max(f64::MIN_POSITIVE);

    // Corrected staggered velocity.
    let mut velocity_diff = 0.0_f64;
    let mut velocity_scale = 0.0_f64;
    for j in 0..ny {
        for i in 0..=nx {
            let cpu_value = cpu.velocity.x.value(i as isize, j as isize);
            let gpu_value = outcome.velocity_x[j * (nx + 1) + i];
            velocity_diff = velocity_diff.max((gpu_value - cpu_value).abs());
            velocity_scale = velocity_scale.max(cpu_value.abs());
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            let cpu_value = cpu.velocity.y.value(i as isize, j as isize);
            let gpu_value = outcome.velocity_y[j * nx + i];
            velocity_diff = velocity_diff.max((gpu_value - cpu_value).abs());
            velocity_scale = velocity_scale.max(cpu_value.abs());
        }
    }
    let velocity_relative = velocity_diff / velocity_scale.max(f64::MIN_POSITIVE);

    // Post-projection divergence over the fluid cells.
    let mut corrected_x = Scalar2D::x_face(fixture.grid.clone());
    let mut corrected_y = Scalar2D::y_face(fixture.grid.clone());
    for j in 0..ny {
        for i in 0..=nx {
            corrected_x.set(i, j, [outcome.velocity_x[j * (nx + 1) + i]]);
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            corrected_y.set(i, j, [outcome.velocity_y[j * nx + i]]);
        }
    }
    let divergence = FaceVector2D {
        x: corrected_x,
        y: corrected_y,
    }
    .divergence();
    let mut max_divergence = 0.0_f64;
    for j in 0..ny {
        for i in 0..nx {
            if fixture.body.contains(i, j) {
                continue;
            }
            max_divergence = max_divergence.max(divergence.value(i as isize, j as isize).abs());
        }
    }

    println!(
        "gpu projection 64^2 body-in-fluid: gpu {} iters / {} syncs ({:e} residual), \
         cpu {} iters ({:e} residual)",
        outcome.iterations, outcome.host_syncs, outcome.residual, cpu.iterations, cpu.residual,
    );
    println!(
        "  pressure max rel diff {:e}, velocity max rel diff {:e}, max |div| {:e} 1/s",
        pressure_relative, velocity_relative, max_divergence,
    );
    for sample in &outcome.convergence {
        println!(
            "  iter {:5}: residual {:e}",
            sample.iterations, sample.residual
        );
    }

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

/// The GPU projection must also accept a warm-started potential, as the flow
/// step passes the previous step's pressure.
#[test]
fn warm_started_projection_agrees_with_the_cpu_solver() {
    let Some((device, _guard)) =
        device_or_skip("warm_started_projection_agrees_with_the_cpu_solver")
    else {
        return;
    };
    let fixture = fixture(64);
    let nx = fixture.grid.nx();
    let ny = fixture.grid.ny();
    let dt = 1.0e-3;
    let tolerance = 1.0e-11;

    // A previous potential from a slightly different step; the predictor is
    // then projected at a new step, so the warm start is not already exact.
    let first = project_velocity(
        &fixture.velocity,
        dt,
        FlowBounds::no_slip(),
        Some(&fixture.body),
        tolerance,
        4000,
        None,
    )
    .expect("cpu projection");
    let mut guess = vec![0.0; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            guess[j * nx + i] = first.pressure.value(i as isize, j as isize);
        }
    }
    let step = 1.01e-3;
    let cpu = project_velocity(
        &fixture.velocity,
        step,
        FlowBounds::no_slip(),
        Some(&fixture.body),
        tolerance,
        4000,
        Some(&guess),
    )
    .expect("cpu projection");

    let mut gpu = PressureProjection::new(
        &device,
        Grid::new(64, 64).expect("gpu grid"),
        ProjectionConfig::new(fixture.grid.dx(), fixture.grid.dy())
            .with_bounds(ProjectionBounds::no_slip())
            .with_tolerance(tolerance)
            .with_max_iterations(4000),
        Some(&fixture.body_mask),
    )
    .expect("gpu projection solver");
    let outcome = gpu
        .project(&fixture.velocity_x, &fixture.velocity_y, step, Some(&guess))
        .expect("gpu projection");

    let mut pressure_diff = 0.0_f64;
    let mut pressure_scale = 0.0_f64;
    for j in 0..ny {
        for i in 0..nx {
            if fixture.body.contains(i, j) {
                continue;
            }
            let cpu_value = cpu.pressure.value(i as isize, j as isize);
            let gpu_value = outcome.pressure[j * nx + i];
            pressure_diff = pressure_diff.max((gpu_value - cpu_value).abs());
            pressure_scale = pressure_scale.max(cpu_value.abs());
        }
    }
    let relative = pressure_diff / pressure_scale.max(f64::MIN_POSITIVE);
    println!(
        "warm-start: gpu {} iters / {} syncs, cpu {} iters, pressure rel diff {:e}",
        outcome.iterations, outcome.host_syncs, cpu.iterations, relative
    );
    assert!(
        relative < 1.0e-8,
        "pressure relative difference {relative:e}"
    );
}

/// Periodic sides wrap the stencil and the velocity update through opposite
/// faces, so the device lapse must match the CPU solver there too.
#[test]
fn periodic_projection_matches_the_cpu_solver() {
    let Some((device, _guard)) = device_or_skip("periodic_projection_matches_the_cpu_solver")
    else {
        return;
    };
    let nx = 32;
    let ny = 32;
    let grid = Grid2D::square(1.0, nx as usize).expect("grid");
    let n = nx as usize;
    let mut velocity_x = vec![0.0; (n + 1) * n];
    let mut velocity_y = vec![0.0; n * (n + 1)];
    let mut ux = Scalar2D::x_face(grid.clone());
    let mut vy = Scalar2D::y_face(grid.clone());
    for j in 0..n {
        for i in 0..=n {
            let x = i as f64 / n as f64;
            let y = (j as f64 + 0.5) / n as f64;
            let value = 0.2
                * (2.0 * std::f64::consts::PI * x).sin()
                * (2.0 * std::f64::consts::PI * y).cos()
                + 0.05 * (6.0 * std::f64::consts::PI * x).cos();
            ux.set(i, j, [value]);
            velocity_x[j * (n + 1) + i] = value;
        }
    }
    for j in 0..=n {
        for i in 0..n {
            let x = (i as f64 + 0.5) / n as f64;
            let y = j as f64 / n as f64;
            let value = -0.2
                * (2.0 * std::f64::consts::PI * x).cos()
                * (2.0 * std::f64::consts::PI * y).sin()
                + 0.05 * (4.0 * std::f64::consts::PI * y).cos();
            vy.set(i, j, [value]);
            velocity_y[j * n + i] = value;
        }
    }
    let dt = 1.0e-3;
    let tolerance = 1.0e-11;
    let cpu = project_velocity(
        &FaceVector2D { x: ux, y: vy },
        dt,
        FlowBounds::periodic(),
        None,
        tolerance,
        4000,
        None,
    )
    .expect("cpu projection");
    let mut gpu = PressureProjection::new(
        &device,
        Grid::new(nx, ny).expect("gpu grid"),
        ProjectionConfig::new(grid.dx(), grid.dy())
            .with_bounds(ProjectionBounds::periodic())
            .with_tolerance(tolerance)
            .with_max_iterations(4000),
        None,
    )
    .expect("gpu projection solver");
    let outcome = gpu
        .project(&velocity_x, &velocity_y, dt, None)
        .expect("gpu projection");

    let mut pressure_diff = 0.0_f64;
    let mut pressure_scale = 0.0_f64;
    for j in 0..ny as usize {
        for i in 0..nx as usize {
            let cpu_value = cpu.pressure.value(i as isize, j as isize);
            pressure_diff =
                pressure_diff.max((outcome.pressure[j * nx as usize + i] - cpu_value).abs());
            pressure_scale = pressure_scale.max(cpu_value.abs());
        }
    }
    let relative = pressure_diff / pressure_scale.max(f64::MIN_POSITIVE);
    println!(
        "periodic: gpu {} iters / {} syncs, cpu {} iters, pressure rel diff {:e}",
        outcome.iterations, outcome.host_syncs, cpu.iterations, relative
    );
    assert!(
        relative < 1.0e-8,
        "pressure relative difference {relative:e}"
    );
}

#[test]
fn all_solid_projection_returns_zero_without_nan() {
    let Some((device, _guard)) = device_or_skip("all_solid_projection_returns_zero_without_nan")
    else {
        return;
    };
    let (nx, ny) = (8_u32, 8_u32);
    let cells = (nx * ny) as usize;
    let body = vec![true; cells];
    let mut gpu = PressureProjection::new(
        &device,
        Grid::new(nx, ny).unwrap(),
        ProjectionConfig::new(1.0 / nx as f64, 1.0 / ny as f64),
        Some(&body),
    )
    .unwrap();
    assert_eq!(gpu.fluid_cells(), 0);
    let solved = gpu.solve(&vec![1.0; cells], None).unwrap();
    assert_eq!(solved.iterations, 0);
    assert_eq!(solved.residual, 0.0);
    assert!(solved.pressure.iter().all(|&p| p == 0.0));

    let vx = vec![0.5; (nx as usize + 1) * ny as usize];
    let vy = vec![-0.25; nx as usize * (ny as usize + 1)];
    let projected = gpu.project(&vx, &vy, 0.1, None).unwrap();
    assert_eq!(projected.iterations, 0);
    assert_eq!(projected.residual, 0.0);
    assert!(projected.pressure.iter().all(|&p| p == 0.0));
    assert!(projected.velocity_x.iter().all(|v| v.is_finite()));
    assert!(projected.velocity_y.iter().all(|v| v.is_finite()));
}
