//! Validation of the `FlowBc::Inflow`/`FlowBc::Outflow` boundary conditions
//! against analytic plane Poiseuille flow.
//!
//! A straight channel of height `H` between no-slip walls (`y = 0` and `y = H`)
//! carries a flow in `x` from an inlet on the low `x` side to a zero-gradient
//! outlet on the high `x` side. The fully developed incompressible solution is
//! the parabola
//!
//! ```text
//! u(y) = 6 U y (H − y) / H²,
//! ```
//!
//! with mean velocity `U` (and peak `1.5 U` at the centreline).
//!
//! * The first test drives a channel with a body force chosen so that the
//!   analytic parabola has mean `U`, runs from rest to steady state, and
//!   compares the mid-channel profile with the parabola.
//! * The second test imposes a **uniform** inlet speed: the flow enters as a
//!   flat plug, develops through the entrance region and approaches the same
//!   parabola downstream. The profiles at several streamwise stations are
//!   reported.
//! * The third test checks that the volume flux through the outlet matches the
//!   inlet flux, and records the post-projection divergence in the outlet cell
//!   layer.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D};

const HEIGHT: f64 = 1.0;
const LENGTH: f64 = 2.0;
const VISCOSITY: f64 = 0.1;
const INFLOW: f64 = 0.1;

/// Analytic Poiseuille profile with mean velocity `mean` between `y = 0` and
/// `y = HEIGHT`.
fn poiseuille(y: f64, mean: f64) -> f64 {
    6.0 * mean * y * (HEIGHT - y) / (HEIGHT * HEIGHT)
}

/// Relative L2 error of the cell-centred `u` profile at column `i` against the
/// analytic parabola with the same mean velocity.
fn profile_error(flow: &IncompressibleFlow, i: usize, mean: f64) -> f64 {
    let grid = flow.grid();
    let mut error = 0.0;
    let mut norm = 0.0;
    for j in 0..grid.ny() {
        let y = (j as f64 + 0.5) * grid.dy();
        let u = 0.5
            * (flow.velocity().x_at(i as isize, j as isize)
                + flow.velocity().x_at(i as isize + 1, j as isize));
        let exact = poiseuille(y, mean);
        error += (u - exact) * (u - exact);
        norm += exact * exact;
    }
    (error / norm).sqrt()
}

/// Volume flux through the `x` faces of column `i`, per unit depth.
fn volume_flux(flow: &IncompressibleFlow, i: usize) -> f64 {
    let grid = flow.grid();
    let mut rate = 0.0;
    for j in 0..grid.ny() {
        rate += flow.velocity().x_at(i as isize, j as isize) * grid.face_area_x();
    }
    rate
}

fn max_outlet_divergence(flow: &IncompressibleFlow) -> f64 {
    let divergence = flow.velocity().divergence();
    let grid = flow.grid();
    let mut max: f64 = 0.0;
    for j in 0..grid.ny() {
        max = max.max(divergence.value(grid.nx() as isize - 1, j as isize).abs());
    }
    max
}

fn max_divergence(flow: &IncompressibleFlow) -> f64 {
    flow.velocity().divergence().max_abs()
}

#[test]
fn developed_channel_matches_the_poiseuille_parabola() {
    let grid = Grid2D::new(0.0, 0.0, LENGTH, HEIGHT, 32, 32).unwrap();
    let body_force = 12.0 * VISCOSITY * INFLOW / (HEIGHT * HEIGHT);
    let config = FlowConfig::new(VISCOSITY)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(INFLOW)
        .with_body_force([body_force, 0.0]);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let run = flow.run(&CflControl::default(), 6.0, 1.0e9).unwrap();
    println!(
        "inflow/outflow poiseuille: {} steps, max CFL {:.3}, mean CG {:.1}, max |div v| {:.2e}",
        run.steps, run.max_courant, run.mean_pressure_iterations, run.max_divergence
    );

    let mid = grid.nx() / 2;
    let error = profile_error(&flow, mid, INFLOW);
    println!(
        "mid-channel L2 error vs analytic parabola: {:.4}%",
        error * 100.0
    );
    assert!(
        error < 0.01,
        "mid-channel profile error {error:e} exceeds 1%"
    );
}

#[test]
fn uniform_inflow_develops_towards_poiseuille() {
    let (nx, ny) = (48, 24);
    let grid = Grid2D::new(0.0, 0.0, LENGTH, HEIGHT, nx, ny).unwrap();
    let viscosity = 0.01;
    let config = FlowConfig::new(viscosity)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(INFLOW);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, _| [INFLOW, 0.0]);
    let run = flow.run(&CflControl::default(), 60.0, 1.0e9).unwrap();
    println!(
        "uniform inlet entry flow: {} steps, max CFL {:.3}, mean CG {:.1}, max |div v| {:.2e}",
        run.steps, run.max_courant, run.mean_pressure_iterations, run.max_divergence
    );

    let stations: [usize; 6] = [0, 4, 12, 24, 36, 46];
    let mut errors = Vec::new();
    for &i in &stations {
        let x = (i as f64 + 0.5) * grid.dx();
        let error = profile_error(&flow, i, INFLOW);
        errors.push(error);
        println!("x = {x:.3}: L2 error vs Poiseuille = {:.3}%", error * 100.0);
    }
    println!("columns normalised u / U_mean:");
    for j in 0..ny {
        let y = (j as f64 + 0.5) * grid.dy();
        print!("  y = {y:.3}:");
        for &i in &stations {
            let u = 0.5
                * (flow.velocity().x_at(i as isize, j as isize)
                    + flow.velocity().x_at(i as isize + 1, j as isize));
            print!(" {:.4}", u / INFLOW);
        }
        println!();
    }
    assert!(*errors.last().unwrap() < *errors.first().unwrap());
    assert!(
        *errors.last().unwrap() < 0.01,
        "outlet profile error {:e}",
        errors.last().unwrap()
    );
}

#[test]
fn outlet_flux_matches_inlet_flux() {
    let grid = Grid2D::new(0.0, 0.0, LENGTH, HEIGHT, 32, 24).unwrap();
    let config = FlowConfig::new(0.01)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(INFLOW);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let run = flow.run(&CflControl::default(), 20.0, 1.0e9).unwrap();
    let nx = grid.nx();
    let q_in = volume_flux(&flow, 0);
    let q_mid = volume_flux(&flow, nx / 2);
    let q_out = volume_flux(&flow, nx);
    let outlet_div = max_outlet_divergence(&flow);
    let domain_div = max_divergence(&flow);
    println!(
        "flux check: Q_in={q_in:.12e}, Q_mid={q_mid:.12e}, Q_out={q_out:.12e}, relative mismatch={:.3e}",
        (q_out - q_in).abs() / q_in.abs()
    );
    println!(
        "post-projection divergence: outlet column max |div| = {outlet_div:.3e}, domain max |div| = {domain_div:.3e}"
    );
    assert!(((q_out - q_in).abs() / q_in.abs()) < 1e-10);
    assert!(outlet_div < 1e-9);
    assert!(domain_div < 1e-9);
    assert!(run.max_divergence < 1e-9);
}
