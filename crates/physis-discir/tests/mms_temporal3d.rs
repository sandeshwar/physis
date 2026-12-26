//! Temporal convergence of the coupled 3D thermal-flow operator split on a
//! fixed grid.
//!
//! The 3D spatial study (`mms_coupled3d.rs`) holds `dt` fixed and shrinks
//! `dx`, which hides any first-order time error. Here the cube grid is fixed
//! at `n = 16` and only the step shrinks, at a fixed short physical time. The
//! same smooth, periodic manufactured solution is used:
//!
//! ```text
//! u =  U sin(kx) cos(ky) cos(kz),   v = -U cos(kx) sin(ky) cos(kz),   w = 0,
//! T = B cos(kx) sin(ky) cos(kz)
//! ```
//!
//! with the steady momentum and temperature sources that make it a smooth
//! periodic solution of the coupled Boussinesq system. The velocity source is
//! sampled from a vector potential so its discrete divergence vanishes
//! exactly, as in the 2D temporal study.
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
//! coupling that limits the coupled run. That diagnostic uses a 24³ cube
//! (`HEUN_GRID_N`) because on the coarser 16³ grid the minmod limiter stays
//! active enough to shave the observed rate to about 1.8.

use physis_discir::flow3d::{Buoyancy3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{Bounds3D, CflControl3D, Grid3D, Location3D, Scalar3D};

const K: f64 = std::f64::consts::TAU;
const U: f64 = 0.2;
const B: f64 = 1.0;
const NU: f64 = 0.01;
const ALPHA: f64 = 0.01;
const BETA: f64 = 0.1;
const GRAVITY: f64 = 9.81;
const T_REF: f64 = 0.0;
const FINAL_TIME: f64 = 0.05;
const GRID_N: usize = 16;
const HEUN_GRID_N: usize = 24;
const HEUN_REFERENCE_DT: f64 = 0.0005;
const DTS: [f64; 3] = [0.01, 0.005, 0.0025];
const REFERENCE_DT: f64 = 0.00025;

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

/// Vector-potential streamfunction of the divergence-free momentum source.
fn source_streamfunction(x: f64, y: f64, z: f64, coefficient: f64) -> f64 {
    coefficient / K * (K * x).sin() * (K * y).sin() * (K * z).cos()
}

fn momentum_source_coefficient() -> f64 {
    3.0 * NU * K * K * U + BETA * GRAVITY * B
}

fn temperature_source(x: f64, y: f64, z: f64) -> f64 {
    let (sx, _) = (K * x).sin_cos();
    let (sy, cy) = (K * y).sin_cos();
    let (_, cz) = (K * z).sin_cos();
    let advective = -U * B * K * sy * cy * cz * cz;
    let diffusive = 3.0 * ALPHA * K * K * B * sx * sy * cz;
    advective + diffusive
}

struct Problem {
    grid: Grid3D,
    capacity: Scalar3D,
    diffusivity: Scalar3D,
    source_x: Scalar3D,
    source_y: Scalar3D,
    source_z: Scalar3D,
    source_t: Scalar3D,
    velocity_norm: Vec<f64>,
    temperature_norm: Vec<f64>,
}

impl Problem {
    fn new(grid_n: usize) -> Self {
        let grid = Grid3D::cube(1.0, grid_n).unwrap();
        let capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
        let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, ALPHA);
        let (source_x, source_y, source_z) = source_faces(&grid);
        let mut source_t = Scalar3D::cell(grid.clone());
        for (i, j, k) in grid.iter_cells() {
            let [x, y, z] = grid.cell_center(i, j, k);
            source_t.set_value(i, j, k, temperature_source(x, y, z));
        }
        source_t.set_bounds(Bounds3D::periodic());

        let mut velocity_norm = Vec::new();
        let [x0, y0, z0] = grid.origin();
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..=grid.nx() {
                    let x = x0 + i as f64 * grid.dx();
                    let y = y0 + (j as f64 + 0.5) * grid.dy();
                    let z = z0 + (k as f64 + 0.5) * grid.dz();
                    velocity_norm.push(exact_velocity(x, y, z)[0]);
                }
            }
        }
        for k in 0..grid.nz() {
            for j in 0..=grid.ny() {
                for i in 0..grid.nx() {
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let y = y0 + j as f64 * grid.dy();
                    let z = z0 + (k as f64 + 0.5) * grid.dz();
                    velocity_norm.push(exact_velocity(x, y, z)[1]);
                }
            }
        }
        for k in 0..=grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    let x = x0 + (i as f64 + 0.5) * grid.dx();
                    let y = y0 + (j as f64 + 0.5) * grid.dy();
                    let z = z0 + k as f64 * grid.dz();
                    velocity_norm.push(exact_velocity(x, y, z)[2]);
                }
            }
        }

        let mut temperature_norm = Vec::new();
        for (i, j, k) in grid.iter_cells() {
            let [x, y, z] = grid.cell_center(i, j, k);
            temperature_norm.push(exact_temperature(x, y, z));
        }

        Self {
            grid,
            capacity,
            diffusivity,
            source_x,
            source_y,
            source_z,
            source_t,
            velocity_norm,
            temperature_norm,
        }
    }

    fn initial_flow(&self) -> IncompressibleFlow3D {
        let config = FlowConfig3D::new(NU)
            .with_buoyancy(Buoyancy3D::new([0.0, -GRAVITY, 0.0], BETA, T_REF))
            .with_bounds(FlowBounds3D::periodic());
        let mut flow = IncompressibleFlow3D::new(self.grid.clone(), config).unwrap();
        flow.set_velocity_fn(exact_velocity);
        flow
    }

    fn initial_temperature(&self) -> Scalar3D {
        let mut temperature =
            Scalar3D::from_fn(self.grid.clone(), Location3D::Cell, exact_temperature);
        temperature.set_bounds(Bounds3D::periodic());
        temperature
    }
}

/// Face-sampled momentum source whose discrete divergence vanishes exactly.
///
/// The source is the curl of `(0, 0, psi)`: `(d psi/dy, -d psi/dx, 0)`.
fn source_faces(grid: &Grid3D) -> (Scalar3D, Scalar3D, Scalar3D) {
    let (dx, dy) = (grid.dx(), grid.dy());
    let [x0, y0, z0] = grid.origin();
    let coefficient = momentum_source_coefficient();
    let mut sx = Scalar3D::x_face(grid.clone());
    let mut sy = Scalar3D::y_face(grid.clone());
    let mut sz = Scalar3D::z_face(grid.clone());
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                let x = x0 + i as f64 * dx;
                let y = y0 + j as f64 * dy;
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                let low = source_streamfunction(x, y, z, coefficient);
                let high = source_streamfunction(x, y + dy, z, coefficient);
                sx.set(i, j, k, [(high - low) / dy]);
            }
        }
    }
    for k in 0..grid.nz() {
        for j in 0..=grid.ny() {
            for i in 0..grid.nx() {
                let x = x0 + i as f64 * dx;
                let y = y0 + j as f64 * dy;
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                let low = source_streamfunction(x, y, z, coefficient);
                let high = source_streamfunction(x + dx, y, z, coefficient);
                sy.set(i, j, k, [-(high - low) / dx]);
            }
        }
    }
    sx.set_bounds(Bounds3D::periodic());
    sy.set_bounds(Bounds3D::periodic());
    sz.set_bounds(Bounds3D::periodic());
    (sx, sy, sz)
}

fn relative_l2(errors: &[f64], norm: &[f64]) -> f64 {
    let numerator: f64 = errors.iter().map(|value| value * value).sum();
    let denominator: f64 = norm.iter().map(|value| value * value).sum();
    (numerator / denominator).sqrt()
}

struct CoupledState {
    flow: IncompressibleFlow3D,
    temperature: Scalar3D,
}

impl CoupledState {
    fn velocity_values(&self) -> Vec<f64> {
        let grid = self.flow.grid();
        let mut values = Vec::new();
        for k in 0..grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..=grid.nx() {
                    values.push(
                        self.flow
                            .velocity()
                            .x_at(i as isize, j as isize, k as isize),
                    );
                }
            }
        }
        for k in 0..grid.nz() {
            for j in 0..=grid.ny() {
                for i in 0..grid.nx() {
                    values.push(
                        self.flow
                            .velocity()
                            .y_at(i as isize, j as isize, k as isize),
                    );
                }
            }
        }
        for k in 0..=grid.nz() {
            for j in 0..grid.ny() {
                for i in 0..grid.nx() {
                    values.push(
                        self.flow
                            .velocity()
                            .z_at(i as isize, j as isize, k as isize),
                    );
                }
            }
        }
        values
    }

    fn temperature_values(&self) -> Vec<f64> {
        let grid = self.flow.grid();
        let mut values = Vec::new();
        for (i, j, k) in grid.iter_cells() {
            values.push(self.temperature.value(i as isize, j as isize, k as isize));
        }
        values
    }
}

fn coupled_step(problem: &Problem, state: &mut CoupledState, dt: f64) {
    let cfl = CflControl3D::new(1.0);
    let flow_step = state
        .flow
        .step(&cfl, dt, Some(&state.temperature), None)
        .unwrap();
    assert!(
        (flow_step.dt - dt).abs() < 1e-12,
        "requested dt {dt} was clamped to {}",
        flow_step.dt
    );

    // Same MMS convention as `mms_temporal.rs`: the divergence-free momentum
    // source is added after the projection, and the thermal source after the
    // Heun update.
    let mut velocity = state.flow.velocity().clone();
    velocity.set_bounds(Bounds3D::periodic());
    velocity.x.axpy(flow_step.dt, &problem.source_x);
    velocity.y.axpy(flow_step.dt, &problem.source_y);
    velocity.z.axpy(flow_step.dt, &problem.source_z);
    state.flow.set_velocity(velocity);

    let model = state
        .flow
        .thermal_model(&problem.capacity, &problem.diffusivity);
    let thermal_step = state.temperature.advance(&model, flow_step.dt).unwrap();
    state.temperature = thermal_step.state;
    state.temperature.axpy(flow_step.dt, &problem.source_t);
    state.temperature.set_bounds(Bounds3D::periodic());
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
    let [x0, y0, z0] = grid.origin();
    let mut errors = Vec::new();
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..=grid.nx() {
                let x = x0 + i as f64 * grid.dx();
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                errors.push(
                    state
                        .flow
                        .velocity()
                        .x_at(i as isize, j as isize, k as isize)
                        - exact_velocity(x, y, z)[0],
                );
            }
        }
    }
    for k in 0..grid.nz() {
        for j in 0..=grid.ny() {
            for i in 0..grid.nx() {
                let x = x0 + (i as f64 + 0.5) * grid.dx();
                let y = y0 + j as f64 * grid.dy();
                let z = z0 + (k as f64 + 0.5) * grid.dz();
                errors.push(
                    state
                        .flow
                        .velocity()
                        .y_at(i as isize, j as isize, k as isize)
                        - exact_velocity(x, y, z)[1],
                );
            }
        }
    }
    for k in 0..=grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let x = x0 + (i as f64 + 0.5) * grid.dx();
                let y = y0 + (j as f64 + 0.5) * grid.dy();
                let z = z0 + k as f64 * grid.dz();
                errors.push(
                    state
                        .flow
                        .velocity()
                        .z_at(i as isize, j as isize, k as isize)
                        - exact_velocity(x, y, z)[2],
                );
            }
        }
    }
    relative_l2(&errors, &problem.velocity_norm)
}

fn exact_temperature_error(problem: &Problem, state: &CoupledState) -> f64 {
    let grid = &problem.grid;
    let mut errors = Vec::new();
    for (i, j, k) in grid.iter_cells() {
        let [x, y, z] = grid.cell_center(i, j, k);
        errors.push(
            state.temperature.value(i as isize, j as isize, k as isize)
                - exact_temperature(x, y, z),
        );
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
fn coupled_3d_temporal_order_is_first_order_from_the_operator_split() {
    let problem = Problem::new(GRID_N);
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
            "coupled 3d n={GRID_N} dt={dt:.4}: exact L2 u={ev:.3e} T={et:.3e} | \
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
        "limiter: `IncompressibleFlow3D::step` advances momentum with an explicit \
         Euler prediction + pressure projection (no second Heun stage), and the \
         projected end-of-step velocity then advects temperature in the split; \
         the thermal Heun sub-step is second order only when the velocity and \
         forcing are not polluted by that first-order coupling"
    );

    for order in &velocity_orders {
        assert!(
            (0.8..=1.3).contains(order),
            "coupled 3D velocity should show first-order temporal convergence, got {velocity_orders:?}"
        );
    }
    for order in &temperature_orders {
        assert!(
            (0.8..=1.3).contains(order),
            "coupled 3D temperature inherits first-order convergence from the split, got {temperature_orders:?}"
        );
    }
}

#[test]
fn temperature_3d_heun_substep_is_second_order_with_prescribed_velocity() {
    let problem = Problem::new(HEUN_GRID_N);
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
            temperature.set_bounds(Bounds3D::periodic());
        }
        temperature
    };

    let reference_steps = (FINAL_TIME / HEUN_REFERENCE_DT).round() as usize;
    let reference = run(reference_steps);
    let reference_values = {
        let mut values = Vec::new();
        for (i, j, k) in problem.grid.iter_cells() {
            values.push(reference.value(i as isize, j as isize, k as isize));
        }
        values
    };

    let mut temporal = Vec::new();
    for dt in DTS {
        let steps = (FINAL_TIME / dt).round() as usize;
        let state = run(steps);
        let mut values = Vec::new();
        for (i, j, k) in problem.grid.iter_cells() {
            values.push(state.value(i as isize, j as isize, k as isize));
        }
        let error = difference_l2(&values, &reference_values, &problem.temperature_norm);
        println!("heun-only 3d n={HEUN_GRID_N} dt={dt:.4}: temporal L2 T={error:.3e}");
        temporal.push(error);
    }
    let heun_orders = orders(&temporal);
    println!("heun-only 3d temporal orders: T={heun_orders:?}");
    for order in &heun_orders {
        assert!(
            *order >= 1.8,
            "prescribed-velocity 3D temperature Heun should be second order, got {heun_orders:?}"
        );
    }
}
