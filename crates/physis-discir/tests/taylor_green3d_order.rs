//! Spatial convergence of the 3D Taylor–Green vortex with TVD-limited advection.
//!
//! On the periodic box `[0, 2π]³` the velocity
//!
//! ```text
//! u =  A sin(x) cos(z) e^{-2νt},   v = 0,   w = -A cos(x) sin(z) e^{-2νt},
//! ```
//!
//! solves the incompressible Navier–Stokes equations exactly: the nonlinear
//! term is a pressure gradient and the field decays as `exp(−νk²t)` with
//! `k² = 2` (rate `2ν`); its kinetic energy decays as `exp(−2νk²t)` with
//! `2νk² = 4ν`.
//!
//! On coarse grids, upwind damping and the under-resolved viscous decay
//! partially cancel. The full cubic runs therefore check actual error at
//! each resolution. For the asymptotic order study we refine the two active
//! axes together and scale the first-order time step as h². A fixed step
//! would eventually make the time integration error dominate.

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{AdvectionScheme, CflControl3D, Grid3D, KahanSum};

const VISCOSITY: f64 = 0.05;
const AMPLITUDE: f64 = 0.05;
/// `2 ν k²` with `k² = 2` for the `x–z` vortex.
const DECAY_RATE: f64 = 4.0 * VISCOSITY;
const DURATION: f64 = 0.02;
const STEPS: usize = 10;
/// The exact solution has zero y derivatives. Four periodic layers span
/// the limited upwind stencil, still covering [0, 2π] in y at every n.
const Y_LAYERS: usize = 4;

fn exact_velocity(x: f64, z: f64, decay: f64) -> [f64; 3] {
    [
        AMPLITUDE * x.sin() * z.cos() * decay,
        0.0,
        -AMPLITUDE * x.cos() * z.sin() * decay,
    ]
}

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

/// Relative L2 velocity error against the analytic field at time `t`.
///
/// Include each staggered face once. Across a periodic seam the final
/// face repeats the first, and the analytic y component is zero.
fn relative_velocity_error(flow: &IncompressibleFlow3D, t: f64) -> f64 {
    let grid = flow.grid().clone();
    let [x0, _, z0] = grid.origin();
    // Velocity decays as `exp(−νk²t)`; the kinetic energy, its square, decays
    // as `exp(−2νk²t)` with `2νk² = DECAY_RATE`.
    let decay = (-2.0 * VISCOSITY * t).exp();
    let mut error = KahanSum::new();
    let mut norm = KahanSum::new();

    for (i, j, k) in grid.iter_cells() {
        let x = x0 + i as f64 * grid.dx();
        let z = z0 + k as f64 * grid.dz();
        let u = exact_velocity(x, z + 0.5 * grid.dz(), decay)[0];
        let w = exact_velocity(x + 0.5 * grid.dx(), z, decay)[2];
        let (i, j, k) = (i as isize, j as isize, k as isize);
        let du = flow.velocity().x_at(i, j, k) - u;
        let dv = flow.velocity().y_at(i, j, k);
        let dw = flow.velocity().z_at(i, j, k) - w;
        error.add(du * du + dv * dv + dw * dw);
        norm.add(u * u + w * w);
    }

    (error.value() / norm.value()).sqrt()
}

fn run(n: usize, ny: usize, steps: usize) -> (f64, IncompressibleFlow3D) {
    let extent = std::f64::consts::TAU;
    let grid = Grid3D::new(0.0, 0.0, 0.0, extent, extent, extent, n, ny, n).unwrap();
    let config = FlowConfig3D::new(VISCOSITY)
        .with_bounds(FlowBounds3D::periodic())
        .with_advection(AdvectionScheme::LimitedSecondOrderUpwind);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|x, _, z| exact_velocity(x, z, 1.0));

    let initial_energy = kinetic_energy(&flow);
    let cfl = CflControl3D::default();
    let dt = DURATION / steps as f64;
    for _ in 0..steps {
        flow.step(&cfl, dt, None, None).unwrap();
    }
    assert!(
        (flow.time() - DURATION).abs() < 1.0e-12,
        "flow advanced to {} instead of {DURATION}",
        flow.time()
    );

    let error = relative_velocity_error(&flow, DURATION);
    let final_energy = kinetic_energy(&flow);
    let measured_rate = -(final_energy / initial_energy).ln() / DURATION;
    let rate_error_percent = ((measured_rate - DECAY_RATE) / DECAY_RATE).abs() * 100.0;
    println!(
        "Taylor–Green {n}×{ny}×{n}, {steps} steps: relative L2 error = {error:e}, decay-rate error = {rate_error_percent:.3}%"
    );
    assert!(
        rate_error_percent < 2.0,
        "n={n}: decay-rate error {rate_error_percent:.3}% exceeds 2%"
    );
    (error, flow)
}

#[test]
fn cubic_grid_velocity_and_decay_match_analytic_vortex() {
    for (n, ceiling) in [(16, 6.5e-6), (32, 2.05e-6), (64, 5.4e-7)] {
        let (error, cube) = run(n, n, STEPS);
        assert!(
            error < ceiling,
            "n={n}: relative L2 error {error:e} exceeds {ceiling:e}"
        );
        if n == 32 {
            // Verify that reducing the inactive direction leaves the
            // staggered velocity field unchanged across all y layers.
            let (_, thin) = run(n, Y_LAYERS, STEPS);
            let a = cube.velocity();
            let b = thin.velocity();
            for (full, reduced) in [(&a.x, &b.x), (&a.y, &b.y), (&a.z, &b.z)] {
                for (i, j, k) in cube.grid().iter_cells() {
                    let (i, k) = (i as isize, k as isize);
                    let actual = full.value(i, j as isize, k);
                    let expected = reduced.value(i, (j % Y_LAYERS) as isize, k);
                    assert!((actual - expected).abs() < 1e-11 * AMPLITUDE);
                }
            }
        }
    }
}

#[test]
fn velocity_error_converges_second_order_and_decay_rate_stays_accurate() {
    let mut previous: Option<f64> = None;
    let mut orders = Vec::new();
    for n in [32_usize, 64, 128] {
        let steps = STEPS * (n / 32).pow(2);
        let (error, _) = run(n, Y_LAYERS, steps);
        if let Some(prev) = previous {
            let order = (prev / error).log2();
            println!("order {} → {n}: {order:.3}", n / 2);
            orders.push(order);
        }
        previous = Some(error);
    }

    let mean = orders.iter().sum::<f64>() / orders.len() as f64;
    println!("3D Taylor–Green mean observed order {mean:.3} (TVD-limited second-order upwind)");
    for order in &orders {
        assert!(
            *order >= 1.8,
            "expected second-order spatial convergence (>= 1.8), got {orders:?}"
        );
    }
}
