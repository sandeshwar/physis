//! Agreement test for the 2D coarse-grid correction: the V-cycle solve must
//! match the Jacobi-only solve of the same masked Poisson problem on the same
//! predictor, inside the acceptance tolerances for pressure, velocity and
//! post-projection divergence.

use physis_discir::{FaceVector2D, Grid2D, Region, Scalar2D};
use physis_gpu::{Device, Grid, PressureProjection, ProjectionBounds, ProjectionConfig};

const N: usize = 48;

fn device_or_skip() -> Option<Device> {
    match Device::new().and_then(|device| {
        PressureProjection::check_limits(&device)?;
        Ok(device)
    }) {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("skipping projection_coarse: no usable GPU adapter ({err})");
            None
        }
    }
}

struct Fixture {
    grid: Grid2D,
    body: Region,
    body_mask: Vec<bool>,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
}

fn body_fixture() -> Fixture {
    let grid = Grid2D::square(1.0, N).expect("cpu grid");
    let body = Region::disk(&grid, [0.5, 0.5], 0.14);
    let dx = grid.dx();
    let dy = grid.dy();
    let mut body_mask = vec![false; N * N];
    for j in 0..N {
        for i in 0..N {
            body_mask[j * N + i] = body.contains(i, j);
        }
    }
    let solid = |i: usize, j: usize| body.contains(i, j);
    let mut velocity_x = vec![0.0; (N + 1) * N];
    let mut velocity_y = vec![0.0; N * (N + 1)];
    for j in 0..N {
        for i in 0..=N {
            let x = i as f64 * dx;
            let y = (j as f64 + 0.5) * dy;
            let raw = 0.2 * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos()
                + 0.05 * (3.0 * std::f64::consts::PI * x).sin() * (y - 0.5);
            let wall = i == 0 || i == N;
            let west = i > 0 && solid(i - 1, j);
            let east = i < N && solid(i, j);
            velocity_x[j * (N + 1) + i] = if wall || west || east { 0.0 } else { raw };
        }
    }
    for j in 0..=N {
        for i in 0..N {
            let x = (i as f64 + 0.5) * dx;
            let y = j as f64 * dy;
            let raw = 0.2 * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin()
                + 0.05 * (x - 0.5) * (2.0 * std::f64::consts::PI * y).sin();
            let wall = j == 0 || j == N;
            let south = j > 0 && solid(i, j - 1);
            let north = j < N && solid(i, j);
            velocity_y[j * N + i] = if wall || south || north { 0.0 } else { raw };
        }
    }
    Fixture {
        grid,
        body,
        body_mask,
        velocity_x,
        velocity_y,
    }
}

fn max_divergence(grid: &Grid2D, corrected: &FaceVector2D, body: &Region) -> f64 {
    let divergence = corrected.divergence();
    let mut max = 0.0_f64;
    for j in 0..N {
        for i in 0..N {
            if body.contains(i, j) {
                continue;
            }
            max = max.max(divergence.value(i as isize, j as isize).abs());
        }
    }
    let _ = grid;
    max
}

#[test]
fn coarse_correction_matches_jacobi_only() {
    let Some(device) = device_or_skip() else {
        return;
    };
    let fixture = body_fixture();
    let dt = 1.0e-3;

    let make = |coarse: bool| {
        PressureProjection::new(
            &device,
            Grid::new(N as u32, N as u32).expect("gpu grid"),
            ProjectionConfig::new(fixture.grid.dx(), fixture.grid.dy())
                .with_bounds(ProjectionBounds::no_slip())
                .with_tolerance(1.0e-11)
                .with_max_iterations(4000)
                .with_coarse_correction(coarse),
            Some(&fixture.body_mask),
        )
        .expect("projection solver")
    };

    let mut jacobi = make(false);
    let jacobi_out = jacobi
        .project(&fixture.velocity_x, &fixture.velocity_y, dt, None)
        .expect("jacobi projection");
    let mut coarse = make(true);
    let coarse_out = coarse
        .project(&fixture.velocity_x, &fixture.velocity_y, dt, None)
        .expect("coarse projection");

    let mut pressure_diff = 0.0_f64;
    let mut pressure_scale = 0.0_f64;
    for (index, &value) in jacobi_out.pressure.iter().enumerate() {
        if fixture.body_mask[index] {
            continue;
        }
        pressure_diff = pressure_diff.max((coarse_out.pressure[index] - value).abs());
        pressure_scale = pressure_scale.max(value.abs());
    }
    let pressure_relative = pressure_diff / pressure_scale.max(f64::MIN_POSITIVE);

    let relative = |coarse_values: &[f64], jacobi_values: &[f64]| {
        let mut diff = 0.0_f64;
        let mut scale = 0.0_f64;
        for (&a, &b) in coarse_values.iter().zip(jacobi_values) {
            diff = diff.max((a - b).abs());
            scale = scale.max(b.abs());
        }
        diff / scale.max(f64::MIN_POSITIVE)
    };
    let velocity_relative = relative(&coarse_out.velocity_x, &jacobi_out.velocity_x)
        .max(relative(&coarse_out.velocity_y, &jacobi_out.velocity_y));

    let corrected = |outcome: &physis_gpu::ProjectionOutcome| {
        let mut x = Scalar2D::x_face(fixture.grid.clone());
        let mut y = Scalar2D::y_face(fixture.grid.clone());
        for j in 0..N {
            for i in 0..=N {
                x.set(i, j, [outcome.velocity_x[j * (N + 1) + i]]);
            }
        }
        for j in 0..=N {
            for i in 0..N {
                y.set(i, j, [outcome.velocity_y[j * N + i]]);
            }
        }
        FaceVector2D { x, y }
    };
    let divergence = max_divergence(&fixture.grid, &corrected(&coarse_out), &fixture.body);

    println!(
        "coarse {} iters vs jacobi {} iters; pressure {:e}, velocity {:e}, divergence {:e}",
        coarse_out.iterations,
        jacobi_out.iterations,
        pressure_relative,
        velocity_relative,
        divergence
    );
    assert!(coarse_out.iterations < jacobi_out.iterations);
    assert!(
        pressure_relative < 1.0e-8,
        "pressure relative difference {pressure_relative:e}"
    );
    assert!(
        velocity_relative < 1.0e-8,
        "velocity relative difference {velocity_relative:e}"
    );
    assert!(
        divergence < 1.0e-10,
        "post-projection divergence {divergence:e}"
    );
}
