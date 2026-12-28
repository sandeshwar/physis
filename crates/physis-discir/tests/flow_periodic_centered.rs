//! Accuracy and configuration checks for centered periodic MAC integration.

use physis_discir::flow::{
    Brinkman, Buoyancy, FlowBounds, FlowConfig, FlowError, IncompressibleFlow,
};
use physis_discir::{CflControl, Grid2D};
use std::f64::consts::TAU;

fn periodic(nu: f64) -> FlowConfig {
    FlowConfig::new(nu).with_bounds(FlowBounds::periodic())
}

fn shear(x: f64, y: f64) -> [f64; 2] {
    [
        0.5 * ((0.25 - (y - 0.5).abs()) / 0.015).tanh(),
        0.045 * (2.0 * TAU * x + 0.1).sin()
            + 0.032 * (3.0 * TAU * x - 0.5).sin()
            + 0.011 * (5.0 * TAU * x + 0.25).sin()
            + 0.01 * (TAU * x).cos(),
    ]
}

// Count each physical staggered face once, excluding the duplicate endpoints.
fn energy(flow: &IncompressibleFlow) -> f64 {
    let vel = flow.velocity();
    let sum: f64 = flow
        .grid()
        .iter_cells()
        .map(|(i, j)| {
            let (i, j) = (i as isize, j as isize);
            vel.x_at(i, j).powi(2) + vel.y_at(i, j).powi(2)
        })
        .sum();
    0.5 * sum * flow.grid().volume()
}

#[test]
fn periodic_shear_keeps_motion_energy_and_tied_faces() {
    let n = 96;
    let mut flow =
        IncompressibleFlow::new(Grid2D::square(1.0, n).unwrap(), periodic(4e-5)).unwrap();
    flow.set_velocity_fn(shear);
    let cfl = CflControl::new(0.58);
    while flow.time() < 0.03 {
        let step = flow
            .step_periodic_centered(&cfl, 0.03 - flow.time())
            .unwrap();
        assert!(step.courant <= cfl.max_courant + 1e-14);
        assert!(step.max_divergence < 1e-10);
        assert!(step.pressure_residual <= flow.config().pressure_tolerance);
        let vel = flow.velocity();
        for k in 0..n as isize {
            assert_eq!(vel.x_at(0, k), vel.x_at(n as isize, k));
            assert_eq!(vel.y_at(k, 0), vel.y_at(k, n as isize));
        }
    }
    // Independent dealiased Fourier vorticity calculation at 128² with
    // SSPRK3, dt=0.005, on the same unit square to 0.03 s.
    let reference = 0.11826385672457453;
    let actual = energy(&flow);
    assert!((actual - reference).abs() < 2e-6, "energy {actual}");
}

#[test]
fn inviscid_taylor_green_is_stationary_with_the_discrete_pressure() {
    let grid = Grid2D::square(TAU, 24).unwrap();
    let rho = 3.2;
    let mut flow = IncompressibleFlow::new(grid.clone(), periodic(0.0).with_density(rho)).unwrap();
    flow.set_velocity_fn(|x, y| [x.sin() * y.cos(), -x.cos() * y.sin()]);
    let initial = flow.velocity().clone();
    for _ in 0..4 {
        flow.step_periodic_centered(&CflControl::default(), 0.025)
            .unwrap();
    }
    // The centered average at a half-cell offset gives cos(h/2) on
    // this mode, hence a factor of cos²(h/2) in the momentum fluxes.
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        let exact =
            0.25 * rho * ((2.0 * x).cos() + (2.0 * y).cos()) * (0.5 * grid.dx()).cos().powi(2);
        let (i, j) = (i as isize, j as isize);
        assert!((flow.pressure().value(i, j) - exact).abs() < 1e-11);
        assert!((flow.velocity().x_at(i, j) - initial.x_at(i, j)).abs() < 1e-13);
        assert!((flow.velocity().y_at(i, j) - initial.y_at(i, j)).abs() < 1e-13);
    }
}

// A uniform U transports and diffuses the transverse velocity sin(x).
// Compare to both the continuum and the exact spatially discretized mode.
fn wave_errors(n: usize, steps: usize) -> [f64; 2] {
    let grid = Grid2D::new(0.0, 0.0, TAU, 1.5, n, 7).unwrap();
    let (nu, u, t) = (0.04, 0.65, 0.2);
    let mut flow = IncompressibleFlow::new(grid.clone(), periodic(nu)).unwrap();
    flow.set_velocity_fn(|x, _| [u, x.sin()]);
    for _ in 0..steps {
        flow.step_periodic_centered(&CflControl::new(0.9), t / steps as f64)
            .unwrap();
    }
    let h = grid.dx();
    let mut space = 0.0;
    let mut time = 0.0;
    assert!((flow.time() - t).abs() < 1e-14);
    for i in 0..n {
        let x = grid.cell_center(i, 0)[0];
        let exact = (-nu * t).exp() * (x - u * t).sin();
        let semi =
            (-nu * t * (2.0 * (h / 2.0).sin() / h).powi(2)).exp() * (x - u * t * h.sin() / h).sin();
        let actual = flow.velocity().y_at(i as isize, 0);
        space += (actual - exact).powi(2);
        time += (actual - semi).powi(2);
    }
    [(space / n as f64).sqrt(), (time / n as f64).sqrt()]
}

#[test]
fn smooth_transport_is_second_order_in_space_and_third_in_time() {
    let a = wave_errors(16, 8);
    let b = wave_errors(32, 8);
    let c = wave_errors(32, 16);
    assert!((3.8..4.2).contains(&(a[0] / b[0])));
    assert!((7.8..8.2).contains(&(b[1] / c[1])));
}

#[test]
fn uniform_force_and_rotational_budget_use_the_full_rk_step() {
    let grid = Grid2D::new(-0.5, 0.25, 0.5, 1.25, 17, 13).unwrap();
    let config = periodic(0.003)
        .with_density(5.0)
        .with_body_force([0.25, -0.4]);
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_body_pivot([0.2, 0.1]);
    flow.set_velocity_fn(|x, y| shear(x + 0.5, y - 0.25));
    let linear = flow.momentum();
    let angular = flow.angular_momentum();
    let step = flow
        .step_periodic_centered(&CflControl::default(), 0.01)
        .unwrap();
    assert_eq!(step.inflow, step.outflow);
    for (k, initial) in linear.into_iter().enumerate() {
        let expected = config.body_force[k] * config.density * step.dt;
        assert!((step.impulse.body[k] - expected).abs() < 1e-14);
        assert!((flow.momentum()[k] - initial - expected).abs() < 1e-13);
    }
    let a = step.angular_impulse;
    let expected = a.advective + a.viscous + a.pressure + a.body;
    assert!((flow.angular_momentum() - angular - expected).abs() < 1e-13);
}

#[test]
fn unsupported_conditions_and_failed_projections_leave_state_unchanged() {
    let grid = Grid2D::square(1.0, 16).unwrap();
    let cfl = CflControl::default();
    for config in [
        FlowConfig::new(0.0),
        periodic(0.0).with_bounds(FlowBounds::channel()),
        periodic(0.0).with_brinkman(Brinkman::new(0.1)),
        periodic(0.0).with_buoyancy(Buoyancy::new([0.0, -9.81], 0.1, 300.0)),
    ] {
        let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
        assert_eq!(
            flow.step_periodic_centered(&cfl, 0.01),
            Err(FlowError::UnsupportedCenteredFlow)
        );
        assert_eq!(flow.time(), 0.0);
    }
    assert!(matches!(
        IncompressibleFlow::new(grid.clone(), periodic(0.0).with_body_force([f64::NAN, 0.0])),
        Err(FlowError::InvalidConfig(_))
    ));
    let mut config = periodic(0.0).with_pressure_tolerance(1e-30);
    config.pressure_max_iterations = 0;
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_velocity_fn(shear);
    let initial = flow.clone();
    assert_eq!(
        flow.step_periodic_centered(&cfl, 0.0),
        Err(FlowError::NonPositiveDt)
    );
    assert_eq!(
        flow.step_periodic_centered(&cfl, f64::NAN),
        Err(FlowError::NonFiniteDt)
    );
    assert!(matches!(
        flow.step_periodic_centered(&cfl, 0.01),
        Err(FlowError::PressureFailed { .. })
    ));
    assert_eq!(flow.time(), 0.0);
    assert_eq!(flow.velocity(), initial.velocity());
    assert_eq!(flow.pressure(), initial.pressure());
}

#[test]
fn time_and_physical_pressure_overflow_leave_state_unchanged() {
    let grid = Grid2D::square(1.0, 8).unwrap();
    let cfl = CflControl::default();
    // At rest without viscosity the CFL places no limit on the step.
    let mut flow = IncompressibleFlow::new(grid.clone(), periodic(0.0)).unwrap();
    flow.step_periodic_centered(&cfl, 1e308).unwrap();
    for (dt, error) in [
        (1e308, FlowError::NonFiniteState),
        (1.0, FlowError::NonPositiveDt),
    ] {
        assert_eq!(flow.step_periodic_centered(&cfl, dt), Err(error));
        assert_eq!(flow.time(), 1e308);
    }

    // The kinematic pressure is finite for this steady vortex, but its
    // conversion to physical pressure exceeds the representable range.
    let mut flow = IncompressibleFlow::new(grid, periodic(0.0).with_density(f64::MAX)).unwrap();
    flow.set_velocity_fn(|x, y| {
        let (sx, cx) = (TAU * x).sin_cos();
        let (sy, cy) = (TAU * y).sin_cos();
        [4.0 * sx * cy, -4.0 * cx * sy]
    });
    let initial = flow.clone();
    assert_eq!(
        flow.step_periodic_centered(&cfl, 0.001),
        Err(FlowError::NonFiniteState)
    );
    assert_eq!(flow.time(), 0.0);
    assert_eq!(flow.velocity(), initial.velocity());
    assert_eq!(flow.pressure(), initial.pressure());
}
