//! Pressure-poisson convergence at scale.
//!
//! The 3D projection solves `-L φ = (1/dt) div u*` with a multigrid-preconditioned
//! conjugate gradient. These tests run the coupled step on a body-in-fluid
//! sphere at `64³` and check that the projection still lands on the same
//! `1e-11` relative residual and `1e-10 s⁻¹` divergence while the preconditioner
//! keeps the warm iteration count small. The wall-clock cost of the coupled
//! step is printed so a regression in the solver is visible in the test log.

use std::f64::consts::PI;
use std::time::Instant;

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{AdvectionScheme, CflControl3D, FaceVector3D, Grid3D, Region3D, Scalar3D};

const TOLERANCE: f64 = 1.0e-11;
const DT: f64 = 1.0e-10;
const SCALE: f64 = 1.0e-10;

/// A divergence-laden predictor over a sphere carved out of the box, in the
/// same fixture shape the GPU projection benchmark uses.
fn fixture(n: usize) -> (Grid3D, Region3D, FaceVector3D) {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let body = Region3D::sphere(&grid, [0.5, 0.5, 0.5], 0.16);
    let (dx, dy, dz) = (grid.dx(), grid.dy(), grid.dz());
    let mut x = Scalar3D::x_face(grid.clone());
    let mut y = Scalar3D::y_face(grid.clone());
    let mut z = Scalar3D::z_face(grid.clone());
    for k in 0..n {
        for j in 0..n {
            for i in 0..=n {
                let px = i as f64 * dx;
                let py = (j as f64 + 0.5) * dy;
                let pz = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * px).sin() * (PI * py).cos() * (PI * pz).cos()
                    + 0.05 * (3.0 * PI * px).sin() * (py - 0.5);
                let wall = i == 0 || i == n;
                let west = i > 0 && body.contains(i - 1, j, k);
                let east = i < n && body.contains(i, j, k);
                let value = if wall || west || east {
                    0.0
                } else {
                    SCALE * raw
                };
                x.set_value(i, j, k, value);
            }
        }
    }
    for k in 0..n {
        for j in 0..=n {
            for i in 0..n {
                let px = (i as f64 + 0.5) * dx;
                let py = j as f64 * dy;
                let pz = (k as f64 + 0.5) * dz;
                let raw = 0.2 * (PI * px).cos() * (PI * py).sin() * (PI * pz).cos()
                    + 0.05 * (px - 0.5) * (2.0 * PI * py).sin();
                let wall = j == 0 || j == n;
                let south = j > 0 && body.contains(i, j - 1, k);
                let north = j < n && body.contains(i, j, k);
                let value = if wall || south || north {
                    0.0
                } else {
                    SCALE * raw
                };
                y.set_value(i, j, k, value);
            }
        }
    }
    for k in 0..=n {
        for j in 0..n {
            for i in 0..n {
                let px = (i as f64 + 0.5) * dx;
                let py = (j as f64 + 0.5) * dy;
                let pz = k as f64 * dz;
                let raw = 0.2 * (PI * px).cos() * (PI * py).cos() * (PI * pz).sin()
                    + 0.03 * (PI * px).sin() * (py - 0.5) * (2.0 * PI * pz).cos();
                let wall = k == 0 || k == n;
                let back = k > 0 && body.contains(i, j, k - 1);
                let front = k < n && body.contains(i, j, k);
                let value = if wall || back || front {
                    0.0
                } else {
                    SCALE * raw
                };
                z.set_value(i, j, k, value);
            }
        }
    }
    (grid, body, FaceVector3D { x, y, z })
}

#[test]
fn body_in_fluid_pressure_solve_at_64_cubed() {
    let n = 64;
    let (grid, body, predict) = fixture(n);
    let config = FlowConfig3D::new(0.0)
        .with_bounds(FlowBounds3D::no_slip())
        .with_advection(AdvectionScheme::Upwind)
        .with_pressure_tolerance(TOLERANCE);
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    let cfl = CflControl3D::default();

    let steps = 3usize;
    let mut cold_iterations = 0usize;
    let mut warm_iterations = 0usize;
    let mut worst_divergence: f64 = 0.0;
    let mut worst_residual: f64 = 0.0;
    let start = Instant::now();
    for step in 0..steps {
        // A small per-step change in the predictor so the warm-started solve
        // has work to do, as a time-stepping momentum predictor would.
        let scale = 1.0 + 1.0e-4 * (step + 1) as f64;
        flow.set_velocity(FaceVector3D {
            x: predict.x.plus_scaled(scale - 1.0, &predict.x),
            y: predict.y.plus_scaled(scale - 1.0, &predict.y),
            z: predict.z.plus_scaled(scale - 1.0, &predict.z),
        });
        let outcome = flow.step(&cfl, DT, None, Some(&body)).unwrap();
        if step == 0 {
            cold_iterations = outcome.pressure_iterations;
        } else {
            warm_iterations += outcome.pressure_iterations;
        }
        worst_divergence = worst_divergence.max(outcome.max_divergence);
        worst_residual = worst_residual.max(outcome.pressure_residual);
    }
    let elapsed = start.elapsed().as_secs_f64();
    let mean_warm = warm_iterations as f64 / (steps - 1) as f64;
    println!(
        "3D pressure n={n}^3: cold {cold_iterations}, warm mean {mean_warm:.1} CG iterations, \
         max residual {:.3e}, max |div v| {:.3e} 1/s, {:.4} s/step",
        worst_residual,
        worst_divergence,
        elapsed / steps as f64
    );

    assert!(
        worst_residual < TOLERANCE,
        "pressure relative residual {worst_residual:e} exceeds {TOLERANCE:e}"
    );
    assert!(
        worst_divergence < 1.0e-10,
        "post-projection divergence {worst_divergence:e} exceeds 1e-10 1/s"
    );
    assert!(
        mean_warm < 64.0,
        "warm CG iterations {mean_warm:.1} suggest the preconditioner regressed"
    );
}

#[test]
fn periodic_pressure_solve_stays_accurate() {
    let n = 24;
    let grid = Grid3D::cube(std::f64::consts::TAU, n).unwrap();
    let config = FlowConfig3D::new(0.0)
        .with_bounds(FlowBounds3D::periodic())
        .with_pressure_tolerance(TOLERANCE);
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    let cfl = CflControl3D::default();
    let mut iterations = [0usize; 2];
    let mut worst_residual: f64 = 0.0;
    let mut worst_divergence: f64 = 0.0;
    for (step, slot) in iterations.iter_mut().enumerate() {
        let scale = SCALE * (1.0 + 1.0e-4 * (step + 1) as f64);
        flow.set_velocity_fn(move |x, y, z| {
            [
                scale * (x.sin() * (2.0 * y).cos() * z.cos() + 0.3 * (3.0 * y).sin()),
                scale * (0.5 * x.cos() * (2.0 * y).sin() * z.cos()),
                scale * (x.sin() * y.cos() * (2.0 * z).sin()),
            ]
        });
        let outcome = flow.step(&cfl, DT, None, None).unwrap();
        *slot = outcome.pressure_iterations;
        worst_residual = worst_residual.max(outcome.pressure_residual);
        worst_divergence = worst_divergence.max(outcome.max_divergence);
    }
    println!(
        "3D periodic pressure n={n}^3: cold {} and warm {} CG iterations, \
         max residual {:.3e}, max |div v| {:.3e} 1/s",
        iterations[0], iterations[1], worst_residual, worst_divergence
    );
    assert!(
        worst_residual < TOLERANCE,
        "pressure relative residual {worst_residual:e} exceeds {TOLERANCE:e}"
    );
    assert!(
        worst_divergence < 1.0e-10,
        "post-projection divergence {worst_divergence:e} exceeds 1e-10 1/s"
    );
    assert!(
        iterations[1] < 64,
        "warm CG iterations {} suggest the preconditioner regressed",
        iterations[1]
    );
}

#[test]
fn zero_cpu_iterations_never_request_a_device_projection() {
    use physis_discir::flow3d::FlowError3D;

    let (grid, body, velocity) = fixture(8);
    let mut config = FlowConfig3D::new(0.0).with_bounds(FlowBounds3D::no_slip());
    config.pressure_max_iterations = 0;
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    flow.set_velocity(velocity);
    let cfl = CflControl3D::default();
    let before = flow.velocity().clone();
    let predictor = flow.predict_velocity(&cfl, DT, None, Some(&body)).unwrap();
    for result in [
        flow.step(&cfl, DT, None, Some(&body)),
        flow.step_from_prediction(&cfl, DT, predictor, None, Some(&body)),
    ] {
        assert!(matches!(
            result,
            Err(FlowError3D::PressureFailed { iterations: 0, residual }) if residual > 0.99
        ));
    }
    assert_eq!(flow.time(), 0.0);
    assert_eq!(flow.velocity(), &before);
}

#[test]
fn device_staging_keeps_the_unprojected_prediction_and_impulse_budget() {
    use physis_discir::flow3d::{Brinkman3D, MomentumBalance3D};

    let (grid, body, _) = fixture(8);
    let config = FlowConfig3D::new(0.01)
        .with_density(998.0)
        .with_brinkman(Brinkman3D::new(1e-4))
        .with_bounds(FlowBounds3D::no_slip());
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    flow.set_velocity_fn(|_, _, _| [0.01, 0.0, 0.0]);
    let cfl = CflControl3D::default();
    let prediction = flow
        .predict_velocity(&cfl, 0.001, None, Some(&body))
        .unwrap();
    let before = flow.velocity().clone();
    let mut wrong_grid = prediction.clone();
    wrong_grid.velocity.x = Scalar3D::x_face(Grid3D::cube(1.0, 3).unwrap());
    assert!(flow.stage_for_device_projection(&cfl, wrong_grid).is_err());
    assert_eq!(flow.time(), 0.0);
    assert_eq!(flow.velocity(), &before);

    let mut budget = MomentumBalance3D::begin(flow.momentum());
    let step = flow
        .stage_for_device_projection(&cfl, prediction.clone())
        .unwrap();
    assert_eq!(flow.time(), prediction.dt);
    assert_eq!(flow.velocity(), &prediction.velocity);
    assert_eq!(step.impulse.drag, prediction.drag);
    assert_eq!(step.impulse.pressure, [0.0; 3]);
    assert!(step.max_divergence > 0.01);
    assert_eq!(step.pressure_iterations, 0);
    assert!(step.pressure_residual.is_infinite());
    budget.account(&step.impulse, step.inflow, step.outflow);
    assert!(budget.finish(flow.momentum()).residual_relative() < 1e-13);
}
