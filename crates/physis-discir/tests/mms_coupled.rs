//! Manufactured-solution convergence for the coupled 2D thermal-flow step.
//!
//! On the periodic unit square we choose the smooth, divergence-free velocity
//! and temperature
//!
//! ```text
//! u =  U sin(kx) cos(ky),   v = -U cos(kx) sin(ky),   T = B cos(kx) sin(ky),
//! ```
//!
//! with `k = 2π`. They solve the steady Boussinesq system
//!
//! ```text
//! -(v·∇)v + ν ∇²v + a_buoy(T) + f = -∇p,
//! -∇·(v T) + α ∇²T + S = 0,
//! ```
//!
//! with the analytic pressure
//!
//! ```text
//! p = (U²/4)(cos 2kx + cos 2ky) - (β g B / 2k) cos(kx) cos(ky)
//! ```
//!
//! and the sources
//!
//! ```text
//! f = (2νk²U + βgB/2) (sin(kx) cos(ky), -cos(kx) sin(ky)),
//! S = -(UBk/2) sin(2ky) + 2αk²B cos(kx) sin(ky).
//! ```
//!
//! The momentum source is divergence free, so adding `dt f` to the face
//! velocity after each projection leaves the periodic field divergence free
//! and makes the steady state of the iteration exactly the discrete
//! manufactured problem. The temperature source is added cell-wise in the same
//! way.
//!
//! The exact solution is periodic, so periodic bounds impose it without a
//! boundary-layer error and the measured rate isolates the spatial
//! discretisation. Each run starts from the exact field and integrates for a
//! short fixed physical time, long enough for the spatial truncation error to
//! dominate without waiting out the slow diffusive decay.
//!
//! The study exposes the order of the shipped coupled schemes. Both the
//! momentum advection (`flow::momentum`'s TVD-limited second-order upwind
//! reconstruction) and the thermal advection (`IncompressibleFlow::thermal_model`
//! selects `AdvectionScheme::LimitedSecondOrderUpwind`) are second order in
//! space: the manufactured solution is smooth, so the limiter stays inactive
//! over most of the domain and the measured rate is close to two. The measured
//! rates are reported rather than tuned to look second order.

use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{Bounds, CflControl, Grid2D, Location, Scalar2D};

const K: f64 = std::f64::consts::TAU;
const U: f64 = 0.2;
const B: f64 = 1.0;
const NU: f64 = 0.01;
const ALPHA: f64 = 0.01;
const BETA: f64 = 0.1;
const GRAVITY: f64 = 9.81;
const T_REF: f64 = 0.0;
const FINAL_TIME: f64 = 0.05;

fn exact_velocity(x: f64, y: f64) -> [f64; 2] {
    [
        U * (K * x).sin() * (K * y).cos(),
        -U * (K * x).cos() * (K * y).sin(),
    ]
}

fn exact_temperature(x: f64, y: f64) -> f64 {
    B * (K * x).cos() * (K * y).sin()
}

/// Streamfunction of the divergence-free momentum source.
fn source_streamfunction(x: f64, y: f64, coefficient: f64) -> f64 {
    coefficient / K * (K * x).sin() * (K * y).sin()
}

fn momentum_source_coefficient() -> f64 {
    2.0 * NU * K * K * U + 0.5 * BETA * GRAVITY * B
}

fn temperature_source(x: f64, y: f64) -> f64 {
    -0.5 * U * B * K * (2.0 * K * y).sin() + 2.0 * ALPHA * K * K * B * (K * x).cos() * (K * y).sin()
}

/// Face-sampled momentum source whose discrete divergence vanishes exactly.
fn source_faces(grid: &Grid2D) -> (Scalar2D, Scalar2D) {
    let (dx, dy) = (grid.dx(), grid.dy());
    let [x0, y0] = grid.origin();
    let coefficient = momentum_source_coefficient();
    let mut sx = Scalar2D::x_face(grid.clone());
    let mut sy = Scalar2D::y_face(grid.clone());
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            let x = x0 + i as f64 * dx;
            let y = y0 + j as f64 * dy;
            let low = source_streamfunction(x, y, coefficient);
            let high = source_streamfunction(x, y + dy, coefficient);
            sx.set(i, j, [(high - low) / dy]);
        }
    }
    for j in 0..=grid.ny() {
        for i in 0..grid.nx() {
            let x = x0 + i as f64 * dx;
            let y = y0 + j as f64 * dy;
            let low = source_streamfunction(x, y, coefficient);
            let high = source_streamfunction(x + dx, y, coefficient);
            sy.set(i, j, [-(high - low) / dx]);
        }
    }
    sx.set_bounds(Bounds::periodic());
    sy.set_bounds(Bounds::periodic());
    (sx, sy)
}

struct Errors {
    velocity: f64,
    temperature: f64,
}

fn relative_l2(errors: &[f64], norm: &[f64]) -> f64 {
    let numerator: f64 = errors.iter().map(|value| value * value).sum();
    let denominator: f64 = norm.iter().map(|value| value * value).sum();
    (numerator / denominator).sqrt()
}

fn run(n: usize) -> Errors {
    let grid = Grid2D::square(1.0, n).unwrap();
    let config = FlowConfig::new(NU)
        .with_buoyancy(Buoyancy::new([0.0, -GRAVITY], BETA, T_REF))
        .with_bounds(FlowBounds::periodic());
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(exact_velocity);

    let mut temperature = Scalar2D::from_fn(grid.clone(), Location::Cell, exact_temperature);
    temperature.set_bounds(Bounds::periodic());

    let capacity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    let diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, ALPHA);
    let (source_x, source_y) = source_faces(&grid);
    let mut source_t = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        source_t.set_value(i, j, temperature_source(x, y));
    }
    source_t.set_bounds(Bounds::periodic());

    let cfl = CflControl::new(0.5);
    while flow.time() < FINAL_TIME - 1.0e-12 {
        let fstep = flow
            .step(&cfl, FINAL_TIME - flow.time(), Some(&temperature), None)
            .unwrap();
        let dt = fstep.dt;

        let mut velocity = flow.velocity().clone();
        velocity.x.set_bounds(Bounds::periodic());
        velocity.y.set_bounds(Bounds::periodic());
        velocity.x.axpy(dt, &source_x);
        velocity.y.axpy(dt, &source_y);
        flow.set_velocity(velocity);

        let model = flow.thermal_model(&capacity, &diffusivity);
        let tstep = temperature.advance(&model, dt).unwrap();
        temperature = tstep.state;
        temperature.axpy(dt, &source_t);
        temperature.set_bounds(Bounds::periodic());
    }

    let [x0, y0] = grid.origin();
    let mut velocity_errors = Vec::new();
    let mut velocity_norm = Vec::new();
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            let x = x0 + i as f64 * grid.dx();
            let y = y0 + (j as f64 + 0.5) * grid.dy();
            let exact = exact_velocity(x, y)[0];
            velocity_errors.push(flow.velocity().x_at(i as isize, j as isize) - exact);
            velocity_norm.push(exact);
        }
    }
    for j in 0..=grid.ny() {
        for i in 0..grid.nx() {
            let x = x0 + (i as f64 + 0.5) * grid.dx();
            let y = y0 + j as f64 * grid.dy();
            let exact = exact_velocity(x, y)[1];
            velocity_errors.push(flow.velocity().y_at(i as isize, j as isize) - exact);
            velocity_norm.push(exact);
        }
    }

    let mut temperature_errors = Vec::new();
    let mut temperature_norm = Vec::new();
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        let exact = exact_temperature(x, y);
        temperature_errors.push(temperature.value(i as isize, j as isize) - exact);
        temperature_norm.push(exact);
    }

    Errors {
        velocity: relative_l2(&velocity_errors, &velocity_norm),
        temperature: relative_l2(&temperature_errors, &temperature_norm),
    }
}

#[test]
fn coupled_manufactured_solution_order_is_second_order() {
    let mut previous: Option<Errors> = None;
    let mut velocity_orders = Vec::new();
    let mut temperature_orders = Vec::new();
    for n in [32, 64, 128] {
        let result = run(n);
        let velocity_order = previous
            .as_ref()
            .map(|prev| (prev.velocity / result.velocity).log2());
        let temperature_order = previous
            .as_ref()
            .map(|prev| (prev.temperature / result.temperature).log2());
        println!(
            "mms n={n:3}: velocity L2 = {:e} order = {velocity_order:?}, temperature L2 = {:e} order = {temperature_order:?}",
            result.velocity, result.temperature
        );
        if let Some(order) = velocity_order {
            velocity_orders.push(order);
        }
        if let Some(order) = temperature_order {
            temperature_orders.push(order);
        }
        previous = Some(result);
    }
    let velocity_mean = velocity_orders.iter().sum::<f64>() / velocity_orders.len() as f64;
    let temperature_mean = temperature_orders.iter().sum::<f64>() / temperature_orders.len() as f64;
    println!(
        "mean orders: velocity {velocity_mean:.3}, temperature {temperature_mean:.3}; second order (>= 1.8): velocity {}, temperature {}",
        velocity_mean >= 1.8,
        temperature_mean >= 1.8
    );
    println!(
        "limiter: TVD-limited second-order upwind in the momentum operator and in thermal_model; neither periodic BCs nor time integration limit the rate"
    );
    for order in &velocity_orders {
        assert!(
            *order >= 1.8,
            "velocity should show second-order convergence (>= 1.8), got {velocity_orders:?}"
        );
    }
    for order in &temperature_orders {
        assert!(
            *order >= 1.8,
            "temperature should show second-order convergence (>= 1.8), got {temperature_orders:?}"
        );
    }
}
