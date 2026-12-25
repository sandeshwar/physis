//! Temporal convergence of the coupled 2D thermal-flow operator split on a
//! fixed grid.
//!
//! The spatial study (`mms_coupled.rs`) holds `dt` fixed and shrinks `dx`,
//! which hides any first-order time error. Here the grid is fixed at `n = 32`
//! and only the step shrinks, at a fixed short physical time. The same smooth,
//! periodic manufactured solution is used:
//!
//! ```text
//! u =  U sin(kx) cos(ky),   v = -U cos(kx) sin(ky),   T = B cos(kx) sin(ky)
//! ```
//!
//! with the steady momentum and temperature sources that make it an exact
//! solution of the coupled Boussinesq system.
//!
//! Each coupled step applies the shipped operator split:
//!
//! ```text
//! momentum prediction (explicit Euler advection/viscosity/buoyancy)
//!   -> pressure projection -> thermal advance (Heun) with projected velocity
//! ```
//!
//! The momentum prediction has only an explicit Euler stage, so the coupled
//! split is expected to be first order in time for velocity even though the
//! scalar thermal sub-step is two-stage Heun. The temperature Heun sub-step is
//! isolated in the second test with the velocity held at the analytic field:
//! that separates the Heun scheme's own temporal rate from the first-order
//! coupling that limits the coupled run.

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
const GRID_N: usize = 32;
const DTS: [f64; 3] = [0.01, 0.005, 0.0025];
const REFERENCE_DT: f64 = 0.00025;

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

struct Problem {
    grid: Grid2D,
    capacity: Scalar2D,
    diffusivity: Scalar2D,
    source_x: Scalar2D,
    source_y: Scalar2D,
    source_t: Scalar2D,
    velocity_norm: Vec<f64>,
    temperature_norm: Vec<f64>,
}

impl Problem {
    fn new() -> Self {
        let grid = Grid2D::square(1.0, GRID_N).unwrap();
        let capacity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
        let diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, ALPHA);
        let (source_x, source_y) = source_faces(&grid);
        let mut source_t = Scalar2D::cell(grid.clone());
        for (i, j) in grid.iter_cells() {
            let [x, y] = grid.cell_center(i, j);
            source_t.set_value(i, j, temperature_source(x, y));
        }
        source_t.set_bounds(Bounds::periodic());

        let mut velocity_norm = Vec::new();
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                let x = grid.origin()[0] + i as f64 * grid.dx();
                let y = grid.origin()[1] + (j as f64 + 0.5) * grid.dy();
                velocity_norm.push(exact_velocity(x, y)[0]);
            }
        }
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let x = grid.origin()[0] + (i as f64 + 0.5) * grid.dx();
                let y = grid.origin()[1] + j as f64 * grid.dy();
                velocity_norm.push(exact_velocity(x, y)[1]);
            }
        }

        let mut temperature_norm = Vec::new();
        for (i, j) in grid.iter_cells() {
            let [x, y] = grid.cell_center(i, j);
            temperature_norm.push(exact_temperature(x, y));
        }

        Self {
            grid,
            capacity,
            diffusivity,
            source_x,
            source_y,
            source_t,
            velocity_norm,
            temperature_norm,
        }
    }

    fn initial_flow(&self) -> IncompressibleFlow {
        let config = FlowConfig::new(NU)
            .with_buoyancy(Buoyancy::new([0.0, -GRAVITY], BETA, T_REF))
            .with_bounds(FlowBounds::periodic());
        let mut flow = IncompressibleFlow::new(self.grid.clone(), config).unwrap();
        flow.set_velocity_fn(exact_velocity);
        flow
    }

    fn initial_temperature(&self) -> Scalar2D {
        let mut temperature =
            Scalar2D::from_fn(self.grid.clone(), Location::Cell, exact_temperature);
        temperature.set_bounds(Bounds::periodic());
        temperature
    }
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

fn relative_l2(errors: &[f64], norm: &[f64]) -> f64 {
    let numerator: f64 = errors.iter().map(|value| value * value).sum();
    let denominator: f64 = norm.iter().map(|value| value * value).sum();
    (numerator / denominator).sqrt()
}

struct CoupledState {
    flow: IncompressibleFlow,
    temperature: Scalar2D,
}

impl CoupledState {
    fn velocity_values(&self) -> Vec<f64> {
        let grid = self.flow.grid();
        let mut values = Vec::new();
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                values.push(self.flow.velocity().x_at(i as isize, j as isize));
            }
        }
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                values.push(self.flow.velocity().y_at(i as isize, j as isize));
            }
        }
        values
    }

    fn temperature_values(&self) -> Vec<f64> {
        let grid = self.flow.grid();
        let mut values = Vec::new();
        for (i, j) in grid.iter_cells() {
            values.push(self.temperature.value(i as isize, j as isize));
        }
        values
    }
}

fn coupled_step(problem: &Problem, state: &mut CoupledState, dt: f64) {
    let cfl = CflControl::new(1.0);
    let flow_step = state
        .flow
        .step(&cfl, dt, Some(&state.temperature), None)
        .unwrap();
    assert!(
        (flow_step.dt - dt).abs() < 1e-12,
        "requested dt {dt} was clamped to {}",
        flow_step.dt
    );

    // Same MMS convention as `mms_coupled.rs`: the divergence-free momentum
    // source is added after the projection, and the thermal source after the
    // Heun update.
    let mut velocity = state.flow.velocity().clone();
    velocity.x.set_bounds(Bounds::periodic());
    velocity.y.set_bounds(Bounds::periodic());
    velocity.x.axpy(flow_step.dt, &problem.source_x);
    velocity.y.axpy(flow_step.dt, &problem.source_y);
    state.flow.set_velocity(velocity);

    let model = state
        .flow
        .thermal_model(&problem.capacity, &problem.diffusivity);
    let thermal_step = state.temperature.advance(&model, flow_step.dt).unwrap();
    state.temperature = thermal_step.state;
    state.temperature.axpy(flow_step.dt, &problem.source_t);
    state.temperature.set_bounds(Bounds::periodic());
}

fn run_coupled(problem: &Problem, steps: usize) -> CoupledState {
    let mut state = CoupledState {
        flow: problem.initial_flow(),
        temperature: problem.initial_temperature(),
    };
    let dt = FINAL_TIME / steps as f64;
    for _ in 0..steps {
        coupled_step(problem, &mut state, dt);
    }
    state
}

fn exact_velocity_error(problem: &Problem, state: &CoupledState) -> f64 {
    let grid = &problem.grid;
    let mut errors = Vec::new();
    for j in 0..grid.ny() {
        for i in 0..=grid.nx() {
            let x = grid.origin()[0] + i as f64 * grid.dx();
            let y = grid.origin()[1] + (j as f64 + 0.5) * grid.dy();
            errors
                .push(state.flow.velocity().x_at(i as isize, j as isize) - exact_velocity(x, y)[0]);
        }
    }
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            let x = grid.origin()[0] + (i as f64 + 0.5) * grid.dx();
            let y = grid.origin()[1] + j as f64 * grid.dy();
            errors
                .push(state.flow.velocity().y_at(i as isize, j as isize) - exact_velocity(x, y)[1]);
        }
    }
    relative_l2(&errors, &problem.velocity_norm)
}

fn exact_temperature_error(problem: &Problem, state: &CoupledState) -> f64 {
    let grid = &problem.grid;
    let mut errors = Vec::new();
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        errors.push(state.temperature.value(i as isize, j as isize) - exact_temperature(x, y));
    }
    relative_l2(&errors, &problem.temperature_norm)
}

fn difference_l2(values: &[f64], reference: &[f64], norm: &[f64]) -> f64 {
    let errors: Vec<f64> = values
        .iter()
        .zip(reference)
        .map(|(value, reference)| value - reference)
        .collect();
    relative_l2(&errors, norm)
}

fn orders(errors: &[f64]) -> Vec<f64> {
    errors
        .windows(2)
        .map(|pair| (pair[0] / pair[1]).log2())
        .collect()
}

#[test]
fn coupled_temporal_order_is_first_order_from_the_operator_split() {
    let problem = Problem::new();
    let reference_steps = (FINAL_TIME / REFERENCE_DT).round() as usize;
    let reference = run_coupled(&problem, reference_steps);
    let reference_velocity = reference.velocity_values();
    let reference_temperature = reference.temperature_values();

    let mut exact_velocity = Vec::new();
    let mut exact_temperature = Vec::new();
    let mut temporal_velocity = Vec::new();
    let mut temporal_temperature = Vec::new();
    let mut states = Vec::new();
    for dt in DTS {
        let steps = (FINAL_TIME / dt).round() as usize;
        let state = run_coupled(&problem, steps);
        let ev = exact_velocity_error(&problem, &state);
        let et = exact_temperature_error(&problem, &state);
        let tv = difference_l2(
            &state.velocity_values(),
            &reference_velocity,
            &problem.velocity_norm,
        );
        let tt = difference_l2(
            &state.temperature_values(),
            &reference_temperature,
            &problem.temperature_norm,
        );
        println!(
            "coupled n={GRID_N} dt={dt:.4}: exact L2 u={ev:.3e} T={et:.3e} | \
             temporal L2 u={tv:.3e} T={tt:.3e}"
        );
        exact_velocity.push(ev);
        exact_temperature.push(et);
        temporal_velocity.push(tv);
        temporal_temperature.push(tt);
        states.push(state);
    }

    println!(
        "exact-error orders (spatial floor dominated): u={:?} T={:?}",
        orders(&exact_velocity),
        orders(&exact_temperature)
    );
    let velocity_orders = orders(&temporal_velocity);
    let temperature_orders = orders(&temporal_temperature);
    println!(
        "temporal orders (fixed grid, vs dt={REFERENCE_DT}): u={velocity_orders:?} T={temperature_orders:?}"
    );

    let mut pairwise_velocity = Vec::new();
    let mut pairwise_temperature = Vec::new();
    for pair in states.windows(2) {
        pairwise_velocity.push(difference_l2(
            &pair[0].velocity_values(),
            &pair[1].velocity_values(),
            &problem.velocity_norm,
        ));
        pairwise_temperature.push(difference_l2(
            &pair[0].temperature_values(),
            &pair[1].temperature_values(),
            &problem.temperature_norm,
        ));
    }
    println!(
        "pairwise orders: u={:?} T={:?}",
        orders(&pairwise_velocity),
        orders(&pairwise_temperature)
    );
    println!(
        "limiter: `IncompressibleFlow::step` advances momentum with an explicit \
         Euler prediction + pressure projection (no second Heun stage), and the \
         projected end-of-step velocity then advects temperature in the split; \
         the thermal Heun sub-step is second order only when the velocity and \
         forcing are not polluted by that first-order coupling"
    );

    for order in &velocity_orders {
        assert!(
            (0.8..=1.3).contains(order),
            "coupled velocity should show first-order temporal convergence, got {velocity_orders:?}"
        );
    }
    for order in &temperature_orders {
        assert!(
            (0.8..=1.3).contains(order),
            "coupled temperature inherits first-order convergence from the split, got {temperature_orders:?}"
        );
    }
}

#[test]
fn temperature_heun_substep_is_second_order_with_prescribed_velocity() {
    let problem = Problem::new();
    let run = |steps: usize| {
        let dt = FINAL_TIME / steps as f64;
        let flow = problem.initial_flow();
        let model = flow.thermal_model(&problem.capacity, &problem.diffusivity);
        let mut temperature = problem.initial_temperature();
        for _ in 0..steps {
            // Half source before and after the Heun advance: a second-order
            // (Strang) forcing, so the source does not mask the Heun rate.
            temperature.axpy(0.5 * dt, &problem.source_t);
            let step = temperature.advance(&model, dt).unwrap();
            temperature = step.state;
            temperature.axpy(0.5 * dt, &problem.source_t);
            temperature.set_bounds(Bounds::periodic());
        }
        temperature
    };

    let reference_steps = (FINAL_TIME / REFERENCE_DT).round() as usize;
    let reference = run(reference_steps);
    let reference_values = {
        let mut values = Vec::new();
        for (i, j) in problem.grid.iter_cells() {
            values.push(reference.value(i as isize, j as isize));
        }
        values
    };

    let mut temporal = Vec::new();
    for dt in DTS {
        let steps = (FINAL_TIME / dt).round() as usize;
        let state = run(steps);
        let mut values = Vec::new();
        for (i, j) in problem.grid.iter_cells() {
            values.push(state.value(i as isize, j as isize));
        }
        let error = difference_l2(&values, &reference_values, &problem.temperature_norm);
        println!("heun-only dt={dt:.4}: temporal L2 T={error:.3e}");
        temporal.push(error);
    }
    let heun_orders = orders(&temporal);
    println!("heun-only temporal orders: T={heun_orders:?}");
    for order in &heun_orders {
        assert!(
            *order >= 1.8,
            "prescribed-velocity temperature Heun should be second order, got {heun_orders:?}"
        );
    }
}
