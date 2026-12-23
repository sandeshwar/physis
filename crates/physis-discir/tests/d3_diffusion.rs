//! Diffusion of a 3D Gaussian against the analytic heat kernel.
//!
//! On an unbounded domain the solution of `dT/dt = alpha ∇²T` from
//! `T0 = exp(-r² / (4 alpha t0))` is the three-dimensional heat kernel
//!
//! ```text
//! T(r, t) = (t0 / (t + t0))^(3/2) * exp(-r² / (4 alpha (t + t0))).
//! ```
//!
//! The periodic box extends several standard deviations past the Gaussian at
//! the final time, so its image contributions are far below the discretisation
//! error and the infinite-domain solution is the reference.

use physis_discir::*;

const ALPHA: f64 = 0.01;
/// Initial Gaussian width in the accuracy run: `sqrt(2 alpha t0) ≈ 0.28 m`.
const ACCURACY_T0: f64 = 4.0;
/// Initial Gaussian width in the refinement run: `sqrt(2 alpha t0) ≈ 0.13 m`.
const REFINEMENT_T0: f64 = 0.8;
/// Relative L2 tolerance required by the acceptance criteria.
const TOLERANCE: f64 = 1e-3;
/// Courant number of the run's fixed step. Heun doubles the explicit diffusion
/// limit of forward Euler, so 0.8 is 40 % of the stable range.
const COURANT: f64 = 0.8;
const FINEST_N: usize = 96;
/// Number of fixed steps in the refinement run. The step comes from the finest
/// grid's stability limit and is reused on every grid, so all three land on the
/// same physical time and only the cell size changes.
const REFINEMENT_STEPS: usize = 8;

fn analytic(x: f64, y: f64, z: f64, t: f64, t0: f64) -> f64 {
    (t0 / (t + t0)).powf(1.5) * (-(x * x + y * y + z * z) / (4.0 * ALPHA * (t + t0))).exp()
}

struct Measurement {
    relative_l2: f64,
    mass_drift: f64,
    dt: f64,
    dx: f64,
}

/// The fixed step used by a grid of `n` cells per axis.
fn stable_step(n: usize, diffusivity: f64) -> f64 {
    let grid = Grid3D::cube(2.0, n).unwrap();
    let model = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, 0.0], diffusivity);
    CflControl3D::new(COURANT)
        .clamp_dt(1.0e9, &model)
        .expect("diffusion has a finite stability limit")
}

/// Diffuses the Gaussian on an `n³` periodic box for `steps` steps of `dt`.
fn run(n: usize, t0: f64, dt: f64, steps: usize) -> Measurement {
    let grid = Grid3D::new(-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, n, n, n).unwrap();
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        analytic(x, y, z, 0.0, t0)
    });
    field.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, 0.0], ALPHA)
        .with_bounds(Bounds3D::periodic());

    let mut ledger = ConservationLedger3D::new();
    ledger.begin_scalar(&field);
    let mut state = field;
    for _ in 0..steps {
        let step = state.advance(&model, dt).unwrap();
        ledger.account_flux(&step.fluxes, dt);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);

    let final_time = dt * steps as f64;
    let (mut error, mut norm) = (0.0, 0.0);
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let exact = analytic(x, y, z, final_time, t0);
        let difference = state.value(i as isize, j as isize, k as isize) - exact;
        error += difference * difference;
        norm += exact * exact;
    }
    Measurement {
        relative_l2: (error / norm).sqrt(),
        mass_drift: report.mass_drift_relative(),
        dt,
        dx: grid.dx(),
    }
}

#[test]
fn gaussian_diffusion_matches_the_analytic_solution() {
    // 96³ cells over 2 m put 14 cells across the initial standard deviation
    // sqrt(2 alpha t0) ≈ 0.28 m.
    let dt = stable_step(FINEST_N, ALPHA);
    let steps = (0.05 / dt).round() as usize;
    let measurement = run(FINEST_N, ACCURACY_T0, dt, steps);
    println!(
        "3d diffusion: n={} dx={:.4e} dt={:.4e} steps={steps} t={:.4} s relative L2 error = {:e}, mass drift = {:e}",
        FINEST_N,
        measurement.dx,
        measurement.dt,
        dt * steps as f64,
        measurement.relative_l2,
        measurement.mass_drift
    );
    assert!(
        measurement.relative_l2 < TOLERANCE,
        "relative L2 error {:e} exceeds {TOLERANCE:e}",
        measurement.relative_l2
    );
    assert!(
        measurement.mass_drift < 1e-12,
        "diffusion must conserve the scalar: {:e}",
        measurement.mass_drift
    );
}

#[test]
fn diffusion_error_converges_second_order() {
    let mut errors = Vec::new();
    let dt = stable_step(FINEST_N, ALPHA);
    for n in [24, 48, FINEST_N] {
        let measurement = run(n, REFINEMENT_T0, dt, REFINEMENT_STEPS);
        println!(
            "3d refinement: n={n:3} steps={} dt={:.4e} t={:.4e} relative L2 = {:e} mass drift = {:e}",
            REFINEMENT_STEPS,
            measurement.dt,
            measurement.dt * REFINEMENT_STEPS as f64,
            measurement.relative_l2,
            measurement.mass_drift
        );
        errors.push(measurement.relative_l2);
    }
    let orders: Vec<f64> = errors
        .windows(2)
        .map(|pair| (pair[0] / pair[1]).log2())
        .collect();
    println!("3d refinement orders (24->48, 48->96): {orders:.3?}");
    assert!(
        orders.iter().all(|order| *order > 1.7),
        "expected second-order diffusion at every refinement, measured {orders:?}"
    );
}
