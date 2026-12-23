//! Taylor–Green vortex decay in 3D against the analytic solution.
//!
//! On the periodic box `[0, 2π]³` the velocity
//!
//! ```text
//! u =  sin(x) cos(z) e^{-4νt},   v = 0,   w = -cos(x) sin(z) e^{-4νt},
//! ```
//!
//! is an exact solution of the 3D incompressible Navier–Stokes equations: the
//! vortex lies in the `x–z` plane, its nonlinear term vanishes by construction,
//! and it decays at `e^{-2νk²t}` with `k² = 2`. Unlike the 2D vortex this field
//! puts the same mode on the `x` and `z` momentum components, so the 3D
//! `z`-face path (and its staggered boundary handling) is exercised.
//!
//! The kinetic energy is `E(t) = A² L³ / 4 · e^{-4νt}`. The test measures the
//! decay rate of the discrete kinetic energy, compares it to the analytic
//! exponent, and checks the energy stays within 2 % of the analytic curve over
//! the decay range. The amplitude (`A = 0.05`) and resolution (`32³`) are the
//! ones the 2D vortex test uses, so the numerical dissipation of the momentum
//! advection — which scales with `|v| h` — stays well under the physical decay
//! `4ν`.

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{CflControl3D, Grid3D, KahanSum};

const VISCOSITY: f64 = 0.05;
const AMPLITUDE: f64 = 0.05;
const DECAY_RATE: f64 = 4.0 * VISCOSITY;

fn kinetic_energy(flow: &IncompressibleFlow3D) -> f64 {
    let grid = flow.grid().clone();
    let volume = grid.volume();
    let mut sum = KahanSum::new();
    for (i, j, k) in grid.iter_cells() {
        let (ii, jj, kk) = (i as isize, j as isize, k as isize);
        let u = 0.5 * (flow.velocity().x_at(ii, jj, kk) + flow.velocity().x_at(ii + 1, jj, kk));
        let v = 0.5 * (flow.velocity().y_at(ii, jj, kk) + flow.velocity().y_at(ii, jj + 1, kk));
        let w = 0.5 * (flow.velocity().z_at(ii, jj, kk) + flow.velocity().z_at(ii, jj, kk + 1));
        sum.add(0.5 * (u * u + v * v + w * w) * volume);
    }
    sum.value()
}

#[test]
fn kinetic_energy_decays_at_the_analytic_rate() {
    let n = 32;
    let extent = std::f64::consts::TAU;
    let grid = Grid3D::cube(extent, n).unwrap();
    let config = FlowConfig3D::new(VISCOSITY).with_bounds(FlowBounds3D::periodic());
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|x, _, z| {
        [
            AMPLITUDE * x.sin() * z.cos(),
            0.0,
            -AMPLITUDE * x.cos() * z.sin(),
        ]
    });

    let initial = kinetic_energy(&flow);
    let exact_initial = AMPLITUDE * AMPLITUDE * extent.powi(3) / 4.0;
    println!(
        "taylor-green n={n}: initial energy {initial:.6e} (continuum {exact_initial:.6e}, face sampling)"
    );
    let cfl = CflControl3D::default();
    let duration = 2.0;
    let mut worst_deviation: f64 = 0.0;
    let mut worst_divergence: f64 = 0.0;
    let mut steps = 0;
    let mut total_iterations = 0usize;
    while flow.time() < duration - 1e-12 {
        let step = flow.step(&cfl, duration - flow.time(), None, None).unwrap();
        steps += 1;
        total_iterations += step.pressure_iterations;
        worst_divergence = worst_divergence.max(step.max_divergence);
        let energy = kinetic_energy(&flow);
        let exact = initial * (-DECAY_RATE * flow.time()).exp();
        worst_deviation = worst_deviation.max(((energy - exact) / exact).abs());
    }

    let measured_rate = -(kinetic_energy(&flow) / initial).ln() / flow.time();
    let rate_error = ((measured_rate - DECAY_RATE) / DECAY_RATE).abs() * 100.0;
    println!(
        "taylor-green n={n}: {steps} steps, mean CG {:.1}, measured decay {measured_rate:.5} /s vs {DECAY_RATE:.5} /s ({rate_error:.3}% error), worst energy deviation {:.3}%, max |div v| {worst_divergence:.3e} 1/s",
        total_iterations as f64 / steps as f64,
        worst_deviation * 100.0
    );

    assert!(worst_divergence < 1.0e-10);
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
