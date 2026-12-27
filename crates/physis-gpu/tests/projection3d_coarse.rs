//! Agreement test for the 3D coarse-grid correction: the V-cycle solve must
//! match the Jacobi-only solve of the same masked Poisson problem on the same
//! predictor, inside the acceptance tolerances for pressure, velocity and
//! post-projection divergence.

use std::f64::consts::PI;

use physis_discir::{FaceVector3D, Grid3D, Region3D, Scalar3D};
use physis_gpu::{
    Device, Grid3D as GpuGrid3D, PressureProjection3D, ProjectionBounds3D, ProjectionConfig3D,
};

const N: usize = 24;

fn device_or_skip() -> Option<Device> {
    match Device::new().and_then(|device| {
        PressureProjection3D::check_limits(&device)?;
        Ok(device)
    }) {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("skipping projection3d_coarse: no usable GPU adapter ({err})");
            None
        }
    }
}

struct Fixture {
    grid: Grid3D,
    body: Region3D,
    body_mask: Vec<bool>,
    velocity_x: Vec<f64>,
    velocity_y: Vec<f64>,
    velocity_z: Vec<f64>,
}

fn body_fixture() -> Fixture {
    let grid = Grid3D::cube(1.0, N).expect("cpu grid");
    let body = Region3D::sphere(&grid, [0.5, 0.5, 0.5], 0.16);
    let dx = grid.dx();
    let dy = grid.dy();
    let dz = grid.dz();
    let scale = 1.0e-10;
    let mut body_mask = vec![false; N * N * N];
    for k in 0..N {
        for j in 0..N {
            for i in 0..N {
                body_mask[i + N * (j + N * k)] = body.contains(i, j, k);
            }
        }
    }
    let solid = |i: usize, j: usize, k: usize| body.contains(i, j, k);
    let mut velocity_x = vec![0.0; (N + 1) * N * N];
    let mut velocity_y = vec![0.0; N * (N + 1) * N];
    let mut velocity_z = vec![0.0; N * N * (N + 1)];
    for k in 0..N {
        for j in 0..N {
            for i in 0..=N {
                let x = i as f64 * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * x).sin() * (PI * y).cos() * (PI * z).cos()
                    + 0.05 * (3.0 * PI * x).sin() * (y - 0.5);
                let wall = i == 0 || i == N;
                let west = i > 0 && solid(i - 1, j, k);
                let east = i < N && solid(i, j, k);
                velocity_x[i + (N + 1) * (j + N * k)] = if wall || west || east {
                    0.0
                } else {
                    scale * raw
                };
            }
        }
    }
    for k in 0..N {
        for j in 0..=N {
            for i in 0..N {
                let x = (i as f64 + 0.5) * dx;
                let y = j as f64 * dy;
                let z = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * x).cos() * (PI * y).sin() * (PI * z).cos()
                    + 0.05 * (x - 0.5) * (2.0 * PI * y).sin();
                let wall = j == 0 || j == N;
                let south = j > 0 && solid(i, j - 1, k);
                let north = j < N && solid(i, j, k);
                velocity_y[i + N * (j + (N + 1) * k)] = if wall || south || north {
                    0.0
                } else {
                    scale * raw
                };
            }
        }
    }
    for k in 0..=N {
        for j in 0..N {
            for i in 0..N {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                let z = k as f64 * dz;
                let raw = 0.2 * (PI * x).cos() * (PI * y).cos() * (PI * z).sin()
                    + 0.03 * (PI * x).sin() * (y - 0.5) * (2.0 * PI * z).cos();
                let wall = k == 0 || k == N;
                let back = k > 0 && solid(i, j, k - 1);
                let front = k < N && solid(i, j, k);
                velocity_z[i + N * (j + N * k)] = if wall || back || front {
                    0.0
                } else {
                    scale * raw
                };
            }
        }
    }
    Fixture {
        grid,
        body,
        body_mask,
        velocity_x,
        velocity_y,
        velocity_z,
    }
}

fn max_divergence(grid: &Grid3D, corrected: &FaceVector3D, body: &Region3D) -> f64 {
    let divergence = corrected.divergence();
    let mut max = 0.0_f64;
    for (i, j, k) in grid.iter_cells() {
        if body.contains(i, j, k) {
            continue;
        }
        max = max.max(divergence.value(i as isize, j as isize, k as isize).abs());
    }
    max
}

#[test]
fn coarse_correction_matches_jacobi_only() {
    let Some(device) = device_or_skip() else {
        return;
    };
    let fixture = body_fixture();
    let dt = 1.0e-10;

    let make = |coarse: bool| {
        PressureProjection3D::new(
            &device,
            GpuGrid3D::new(N as u32, N as u32, N as u32).expect("gpu grid"),
            ProjectionConfig3D::new(fixture.grid.dx(), fixture.grid.dy(), fixture.grid.dz())
                .with_bounds(ProjectionBounds3D::no_slip())
                .with_tolerance(1.0e-11)
                .with_max_iterations(4000)
                .with_coarse_correction(coarse),
            Some(&fixture.body_mask),
        )
        .expect("projection solver")
    };

    let mut jacobi = make(false);
    let jacobi_out = jacobi
        .project(
            &fixture.velocity_x,
            &fixture.velocity_y,
            &fixture.velocity_z,
            dt,
            None,
        )
        .expect("jacobi projection");
    let mut coarse = make(true);
    let coarse_out = coarse
        .project(
            &fixture.velocity_x,
            &fixture.velocity_y,
            &fixture.velocity_z,
            dt,
            None,
        )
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
        .max(relative(&coarse_out.velocity_y, &jacobi_out.velocity_y))
        .max(relative(&coarse_out.velocity_z, &jacobi_out.velocity_z));

    let corrected = |outcome: &physis_gpu::ProjectionOutcome3D| {
        let mut x = Scalar3D::x_face(fixture.grid.clone());
        let mut y = Scalar3D::y_face(fixture.grid.clone());
        let mut z = Scalar3D::z_face(fixture.grid.clone());
        for k in 0..N {
            for j in 0..N {
                for i in 0..=N {
                    x.set(i, j, k, [outcome.velocity_x[i + (N + 1) * (j + N * k)]]);
                }
            }
        }
        for k in 0..N {
            for j in 0..=N {
                for i in 0..N {
                    y.set(i, j, k, [outcome.velocity_y[i + N * (j + (N + 1) * k)]]);
                }
            }
        }
        for k in 0..=N {
            for j in 0..N {
                for i in 0..N {
                    z.set(i, j, k, [outcome.velocity_z[i + N * (j + N * k)]]);
                }
            }
        }
        FaceVector3D { x, y, z }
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
