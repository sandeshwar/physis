//! Diffusion of a Gaussian against the analytic heat kernel.
//!
//! On an unbounded domain the solution of `dT/dt = alpha ∇²T` from
//! `T0 = exp(-r² / (4 alpha t0))` is
//!
//! ```text
//! T(r, t) = t0 / (t + t0) * exp(-r² / (4 alpha (t + t0))).
//! ```
//!
//! The periodic box is 40 initial standard deviations wide, so the
//! infinite-domain solution is the exact solution of the periodic problem to
//! machine precision.

use physis_discir::*;

const ALPHA: f64 = 0.01;
const T0: f64 = 0.1;
/// Relative L2 tolerance required by the acceptance criteria.
const TOLERANCE: f64 = 1e-3;

fn analytic(x: f64, y: f64, t: f64) -> f64 {
    T0 / (t + T0) * (-(x * x + y * y) / (4.0 * ALPHA * (t + T0))).exp()
}

#[test]
fn gaussian_diffusion_matches_the_analytic_solution() {
    // 320² cells put more than five cells across the initial standard
    // deviation sqrt(2 alpha t0) ≈ 0.045 m.
    let n = 320;
    let grid = Grid2D::new(-1.0, -1.0, 1.0, 1.0, n, n).unwrap();
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, analytic_at_zero);
    field.set_bounds(Bounds::periodic());

    let model =
        AdvectionDiffusion::uniform(&grid, [0.0, 0.0], ALPHA).with_bounds(Bounds::periodic());
    let control = CflControl::new(0.5);
    let dt = control
        .clamp_dt(1.0e3, &model)
        .expect("the diffusion limit is finite")
        * 0.8;
    let steps = 50;

    let mut ledger = ConservationLedger::new();
    ledger.begin_scalar(&field);
    let mut state = field;
    for _ in 0..steps {
        let step = state.advance(&model, dt).unwrap();
        ledger.account_flux(&step.fluxes, dt);
        state = step.state;
    }
    let report = ledger.finish(Some(&state), None);
    let time = dt * steps as f64;

    let mut error = 0.0;
    let mut norm = 0.0;
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        let exact = analytic(x, y, time);
        let difference = state.value(i as isize, j as isize) - exact;
        error += difference * difference;
        norm += exact * exact;
    }
    let relative = (error / norm).sqrt();
    println!(
        "diffusion: n={n} dx={:.4e} dt={dt:.4e} t={time:.4} s, relative L2 error = {relative:e}",
        grid.dx()
    );
    println!("{report}");
    assert!(
        relative < TOLERANCE,
        "relative L2 error {relative:e} exceeds {TOLERANCE:e}"
    );
    assert!(
        report.mass_drift_relative() < 1e-12,
        "diffusion should conserve the scalar: {}",
        report.mass_drift_relative()
    );
    assert!(time > 0.0);
}

fn analytic_at_zero(x: f64, y: f64) -> f64 {
    analytic(x, y, 0.0)
}

#[test]
fn diffusion_error_converges_second_order() {
    // Two resolutions, same physical time: halving dx must quarter the error.
    let time = 0.01;
    let errors: Vec<f64> = [96, 192]
        .into_iter()
        .map(|n| {
            let grid = Grid2D::new(-1.0, -1.0, 1.0, 1.0, n, n).unwrap();
            let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, analytic_at_zero);
            field.set_bounds(Bounds::periodic());
            let model = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], ALPHA)
                .with_bounds(Bounds::periodic());
            let dt = 0.4 * grid.dx() * grid.dx() / (4.0 * ALPHA);
            let steps = (time / dt).round() as usize;
            let mut state = field;
            for _ in 0..steps {
                state = state.advance(&model, dt).unwrap().state;
            }
            let mut error = 0.0;
            let mut norm = 0.0;
            for (i, j) in grid.iter_cells() {
                let [x, y] = grid.cell_center(i, j);
                let exact = analytic(x, y, dt * steps as f64);
                let difference = state.value(i as isize, j as isize) - exact;
                error += difference * difference;
                norm += exact * exact;
            }
            (error / norm).sqrt()
        })
        .collect();
    let order = (errors[0] / errors[1]).log2();
    println!(
        "diffusion order: {} -> {} (measured {order:.2})",
        errors[0], errors[1]
    );
    assert!(
        order > 1.7,
        "expected second-order diffusion, measured {order}"
    );
}
