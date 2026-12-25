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
//! `2νk² = 4ν`. The velocity is smooth and divergence-free, so the
//! minmod limiter in [`AdvectionScheme::LimitedSecondOrderUpwind`] is inactive
//! over the bulk of the domain and the momentum operator should show its
//! second-order spatial accuracy. The study refines `n = 16, 32, 64` at fixed
//! viscosity and a short integration time so that the spatial truncation error
//! dominates the time-stepping error; the L2 error against the analytic decay,
//! the measured decay rate, and the observed order are reported.
//!
//! Alongside the order study the test checks that the kinetic-energy decay
//! rate stays within 2 % of the analytic rate at every resolution, keeping the
//! resolution-accuracy claim honest.

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{AdvectionScheme, CflControl3D, Grid3D, KahanSum};

const VISCOSITY: f64 = 0.05;
const AMPLITUDE: f64 = 0.05;
/// `2 ν k²` with `k² = 2` for the `x–z` vortex.
const DECAY_RATE: f64 = 4.0 * VISCOSITY;
const DURATION: f64 = 0.02;
const STEPS: usize = 10;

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
/// The staggered velocity lives on the `x` and `z` face centres; the error is
/// gathered there for the two active components. The `y` component is
/// identically zero in the analytic field and remains zero to round-off.
fn relative_velocity_error(flow: &IncompressibleFlow3D, t: f64) -> f64 {
    let grid = flow.grid().clone();
    let [x0, _, z0] = grid.origin();
    // Velocity decays as `exp(−νk²t)`; the kinetic energy, its square, decays
    // as `exp(−2νk²t)` with `2νk² = DECAY_RATE`.
    let decay = (-2.0 * VISCOSITY * t).exp();
    let mut error = KahanSum::new();
    let mut norm = KahanSum::new();

    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                let x = x0 + i as f64 * grid.dx();
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                let exact = exact_velocity(x, z, decay)[0];
                let actual = flow.velocity().x_at(i as isize, j as isize, k as isize);
                let diff = actual - exact;
                error.add(diff * diff);
                norm.add(exact * exact);
            }
        }
    }
    for k in 0..=grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let x = x0 + (i as f64 + 0.5) * grid.dx();
                let z = z0 + k as f64 * grid.dz();
                let exact = exact_velocity(x, z, decay)[2];
                let actual = flow.velocity().z_at(i as isize, j as isize, k as isize);
                let diff = actual - exact;
                error.add(diff * diff);
                norm.add(exact * exact);
            }
        }
    }

    (error.value() / norm.value()).sqrt()
}

fn run(n: usize) -> (f64, f64) {
    let extent = std::f64::consts::TAU;
    let grid = Grid3D::cube(extent, n).unwrap();
    let config = FlowConfig3D::new(VISCOSITY)
        .with_bounds(FlowBounds3D::periodic())
        .with_advection(AdvectionScheme::LimitedSecondOrderUpwind);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|x, _, z| exact_velocity(x, z, 1.0));

    let initial_energy = kinetic_energy(&flow);
    let cfl = CflControl3D::default();
    let dt = DURATION / STEPS as f64;
    for _ in 0..STEPS {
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
    (error, rate_error_percent)
}

#[test]
fn velocity_error_converges_second_order_and_decay_rate_stays_accurate() {
    let mut previous: Option<f64> = None;
    let mut orders = Vec::new();
    for n in [16, 32, 64] {
        let (error, rate_error_percent) = run(n);
        let order = previous.map(|prev| (prev / error).log2());
        println!(
            "taylor-green 3d n={n:3}: relative L2 error = {error:e}, order = {order:?}, decay-rate error = {rate_error_percent:.3}%"
        );
        if let Some(order) = order {
            orders.push(order);
        }
        previous = Some(error);
        assert!(
            rate_error_percent < 2.0,
            "n={n}: decay-rate error {rate_error_percent:.3}% exceeds 2%"
        );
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
