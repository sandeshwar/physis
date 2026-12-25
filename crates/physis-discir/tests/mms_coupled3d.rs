//! Manufactured-solution convergence for the 3D coupled thermal transport.
//!
//! On the periodic unit cube we choose the smooth, divergence-free velocity
//!
//! ```text
//! u = U sin(kx) cos(ky) cos(kz),   v = -U cos(kx) sin(ky) cos(kz),   w = 0,
//! T = B cos(kx) sin(ky) cos(kz),
//! ```
//!
//! with `k = 2π`. The temperature solves the steady advection–diffusion
//! equation
//!
//! ```text
//! -∇·(v T) + α ∇²T + S = 0,
//! ```
//!
//! with the source `S = v·∇T - α ∇²T`. The velocity is prescribed analytically
//! and held fixed, so the study isolates the 3D thermal advection model
//! (`IncompressibleFlow3D::thermal_model`, TVD-limited second-order upwind)
//! from the momentum solve. The exact solution is periodic, so periodic bounds
//! impose it without a boundary-layer error and the measured rate isolates the
//! spatial discretisation. Each run starts from the exact field and integrates
//! for a short fixed physical time, long enough for the spatial truncation
//! error to dominate without waiting out the slow diffusive decay.
//!
//! On the smooth solution the minmod limiter is inactive over most of the
//! domain, so the measured rate is close to two.

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{Bounds3D, CflControl3D, Grid3D, Location3D, Scalar3D};

const K: f64 = std::f64::consts::TAU;
const U: f64 = 0.2;
const B: f64 = 1.0;
const ALPHA: f64 = 0.01;
const FINAL_TIME: f64 = 0.05;

fn exact_velocity(x: f64, y: f64, z: f64) -> [f64; 3] {
    [
        U * (K * x).sin() * (K * y).cos() * (K * z).cos(),
        -U * (K * x).cos() * (K * y).sin() * (K * z).cos(),
        0.0,
    ]
}

fn exact_temperature(x: f64, y: f64, z: f64) -> f64 {
    B * (K * x).cos() * (K * y).sin() * (K * z).cos()
}

/// `S = v·∇T - α ∇²T` for the manufactured solution above.
fn temperature_source(x: f64, y: f64, z: f64) -> f64 {
    let (_, cx) = (K * x).sin_cos();
    let (sy, cy) = (K * y).sin_cos();
    let (_, cz) = (K * z).sin_cos();
    let advective = -U * B * K * cz * cz * sy * cy;
    let diffusive = 3.0 * ALPHA * K * K * B * cx * sy * cz;
    advective + diffusive
}

fn relative_l2(errors: &[f64], norm: &[f64]) -> f64 {
    let numerator: f64 = errors.iter().map(|value| value * value).sum();
    let denominator: f64 = norm.iter().map(|value| value * value).sum();
    (numerator / denominator).sqrt()
}

fn run(n: usize) -> f64 {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let config = FlowConfig3D::new(ALPHA)
        .with_bounds(FlowBounds3D::periodic())
        .with_pressure_tolerance(1.0e-11);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(exact_velocity);

    let mut temperature = Scalar3D::from_fn(grid.clone(), Location3D::Cell, exact_temperature);
    temperature.set_bounds(Bounds3D::periodic());

    let capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, ALPHA);
    let mut source = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        source.set_value(i, j, k, temperature_source(x, y, z));
    }
    source.set_bounds(Bounds3D::periodic());

    let cfl = CflControl3D::new(0.5);
    let mut time = 0.0;
    while time < FINAL_TIME - 1.0e-12 {
        let model = flow.thermal_model(&capacity, &diffusivity);
        let Some(stable) = cfl.stable_dt(&model) else {
            break;
        };
        let dt = stable.min(FINAL_TIME - time);
        let tstep = temperature.advance(&model, dt).unwrap();
        temperature = tstep.state;
        temperature.axpy(dt, &source);
        temperature.set_bounds(Bounds3D::periodic());
        time += dt;
    }

    let mut errors = Vec::new();
    let mut norm = Vec::new();
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        let exact = exact_temperature(x, y, z);
        errors.push(temperature.value(i as isize, j as isize, k as isize) - exact);
        norm.push(exact);
    }
    relative_l2(&errors, &norm)
}

#[test]
fn coupled_3d_manufactured_solution_order_is_second_order() {
    let mut previous: Option<f64> = None;
    let mut orders = Vec::new();
    for n in [16, 32, 64] {
        let error = run(n);
        let order = previous.map(|prev| (prev / error).log2());
        println!("mms 3d n={n:3}: temperature L2 = {error:e} order = {order:?}");
        if let Some(order) = order {
            orders.push(order);
        }
        previous = Some(error);
    }
    let mean = orders.iter().sum::<f64>() / orders.len() as f64;
    println!(
        "3D mean temperature order {mean:.3}; TVD-limited second-order upwind in thermal_model"
    );
    for order in &orders {
        assert!(
            *order >= 1.8,
            "3D temperature should show second-order convergence (>= 1.8), got {orders:?}"
        );
    }
}
