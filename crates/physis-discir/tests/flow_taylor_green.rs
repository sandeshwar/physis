//! Taylor–Green vortex decay against the analytic solution.
//!
//! On the periodic box `[0, 2π]²` the velocity
//!
//! ```text
//! u =  sin(x) cos(y) e^{-2νt},   v = -cos(x) sin(y) e^{-2νt}
//! ```
//!
//! solves the incompressible Navier–Stokes equations with pressure
//! `p = ¼ (cos 2x + cos 2y) e^{-4νt}`. Its kinetic energy is
//!
//! ```text
//! E(t) = π² e^{-4νt},
//! ```
//!
//! i.e. `exp(−2ν k² t)` with `k² = 2` for this mode. The test measures the
//! decay rate of the discrete kinetic energy and compares it to the analytic
//! exponent, and checks the energy stays within 2 % of the analytic curve over
//! the decay range.
//!
//! The second-order upwind momentum advection adds a numerical viscosity that
//! scales with `|v| h`. At the O(1) Reynolds number and `64²` resolution used
//! here that extra decay keeps the energy within 2 %; a faster vortex would
//! need a finer grid, which is the scheme's resolution limit.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D, KahanSum};

const VISCOSITY: f64 = 0.05;
const AMPLITUDE: f64 = 0.05;
const DECAY_RATE: f64 = 4.0 * VISCOSITY;

fn kinetic_energy(flow: &IncompressibleFlow) -> f64 {
    let grid = flow.grid().clone();
    let volume = grid.volume();
    let mut sum = KahanSum::new();
    for (i, j) in grid.iter_cells() {
        let (ii, jj) = (i as isize, j as isize);
        let u = 0.5 * (flow.velocity().x_at(ii, jj) + flow.velocity().x_at(ii + 1, jj));
        let v = 0.5 * (flow.velocity().y_at(ii, jj) + flow.velocity().y_at(ii, jj + 1));
        sum.add(0.5 * (u * u + v * v) * volume);
    }
    sum.value()
}

#[test]
fn kinetic_energy_decays_at_the_analytic_rate() {
    let n = 64;
    let extent = std::f64::consts::TAU;
    let grid = Grid2D::new(0.0, 0.0, extent, extent, n, n).unwrap();
    let config = FlowConfig::new(VISCOSITY).with_bounds(FlowBounds::periodic());
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|x, y| {
        [
            AMPLITUDE * x.sin() * y.cos(),
            -AMPLITUDE * x.cos() * y.sin(),
        ]
    });

    let initial = kinetic_energy(&flow);
    let cfl = CflControl::default();
    let duration = 2.0;
    let mut worst_deviation: f64 = 0.0;
    let mut steps = 0;
    let mut total_iterations = 0usize;
    while flow.time() < duration - 1e-12 {
        let step = flow.step(&cfl, duration - flow.time(), None, None).unwrap();
        steps += 1;
        total_iterations += step.pressure_iterations;
        let energy = kinetic_energy(&flow);
        let exact = initial * (-DECAY_RATE * flow.time()).exp();
        worst_deviation = worst_deviation.max(((energy - exact) / exact).abs());
    }

    let measured_rate = -(kinetic_energy(&flow) / initial).ln() / flow.time();
    let rate_error = ((measured_rate - DECAY_RATE) / DECAY_RATE).abs() * 100.0;
    println!(
        "taylor-green n={n}: {steps} steps, mean CG {:.1}, measured decay {measured_rate:.5} /s vs {DECAY_RATE:.5} /s ({rate_error:.3}% error), worst energy deviation {:.3}%",
        total_iterations as f64 / steps as f64,
        worst_deviation * 100.0
    );

    assert!(
        rate_error < 2.0,
        "decay-rate error {rate_error:.3}% exceeds 2%"
    );
    assert!(
        worst_deviation < 0.02,
        "kinetic energy deviated {:.3}% from the analytic curve",
        worst_deviation * 100.0
    );
}

#[test]
fn divergence_is_driven_to_round_off() {
    let n = 32;
    let grid = Grid2D::square(std::f64::consts::TAU, n).unwrap();
    let config = FlowConfig::new(VISCOSITY).with_bounds(FlowBounds::periodic());
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_velocity_fn(|x, y| {
        [
            AMPLITUDE * x.sin() * y.cos(),
            -AMPLITUDE * x.cos() * y.sin(),
        ]
    });
    let step = flow
        .step(&CflControl::default(), 1.0e9, None, None)
        .unwrap();
    println!(
        "projection: {} CG iterations, residual {:e}, max |div v| {:e}",
        step.pressure_iterations, step.pressure_residual, step.max_divergence
    );
    assert!(step.max_divergence < 1e-9);
}
