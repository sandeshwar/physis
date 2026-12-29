//! Flow stability: the step is clamped to the same advection-plus-diffusion
//! Courant limit the scalar solver uses, with `ν` as the diffusivity.

use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, FlowError, IncompressibleFlow};
use physis_discir::{AdvectionDiffusion, CflControl, FaceVector2D, Grid2D, Location, Scalar2D};

fn moving_flow(n: usize) -> IncompressibleFlow {
    let grid = Grid2D::square(1.0, n).unwrap();
    let config = FlowConfig::new(1.0e-3).with_bounds(FlowBounds::periodic());
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_velocity_fn(|_, _| [0.7, 0.25]);
    flow
}

#[test]
fn requested_dt_is_clamped_and_the_step_stays_stable() {
    let flow = moving_flow(48);
    let control = CflControl::new(0.5);
    let limit = flow.stable_dt(&control).expect("moving flow has a limit");

    let clamped = flow.clamp_dt(&control, 1.0e9).unwrap();
    assert!(clamped <= limit);
    assert!(clamped < 1.0e9);
    println!("flow stability limit: {limit:.6e} s, clamped request -> {clamped:.6e} s");

    // Invalid requests are rejected, not clamped.
    assert!(flow.clamp_dt(&control, 0.0).is_err());
    assert!(flow.clamp_dt(&control, f64::NAN).is_err());
}

#[test]
fn the_limit_matches_the_existing_diffusion_bound() {
    let flow = moving_flow(32);
    let control = CflControl::new(0.5);
    // The flow limit is exactly the scalar CflControl limit for the same
    // velocity with kinematic viscosity as the diffusivity.
    let grid = flow.grid().clone();
    let mut model = AdvectionDiffusion::uniform(&grid, [0.0, 0.0], 1.0e-3);
    model.velocity = FaceVector2D {
        x: flow.velocity().x.clone(),
        y: flow.velocity().y.clone(),
    };
    let reference = control.stable_dt(&model).unwrap();
    let limit = flow.stable_dt(&control).unwrap();
    assert!((limit - reference).abs() <= 1e-12 * reference);

    // A still fluid is limited only by diffusion.
    let still = IncompressibleFlow::new(
        grid.clone(),
        FlowConfig::new(1.0e-3).with_bounds(FlowBounds::periodic()),
    )
    .unwrap();
    let diffusion_only = still.stable_dt(&control).unwrap();
    let dx = grid.dx();
    let expected = 0.5 / (4.0 * 1.0e-3 / (dx * dx));
    assert!((diffusion_only - expected).abs() <= 1e-12 * expected);
    println!("diffusion-only limit {diffusion_only:.6e} s, expected {expected:.6e} s");
}

#[test]
fn stepping_past_the_limit_is_clamped_inside_the_step() {
    let mut flow = moving_flow(40);
    let control = CflControl::new(0.5);
    let limit = flow.stable_dt(&control).unwrap();
    let step = flow.step(&control, 1.0e9, None, None).unwrap();
    println!(
        "requested 1e9 s, took {:.6e} s (limit {limit:.6e} s), CFL {:.4}",
        step.dt, step.courant
    );
    assert!(step.dt <= limit + 1e-12);
    assert!(step.courant <= control.max_courant + 1e-9);
    assert!(flow.velocity().x.max_abs().is_finite());
}

#[test]
fn body_force_at_rest_bounds_the_step_and_reports_the_post_step_courant() {
    let grid = Grid2D::square(1.0, 16).unwrap();
    let config = FlowConfig::new(0.0).with_body_force([1.0, 0.0]);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let control = CflControl::new(0.5);
    let limit = flow
        .stable_dt(&control)
        .expect("a body force at rest must have a finite limit");
    let cell = grid.dx().min(grid.dy());
    let expected = (control.max_courant * cell / 2.0).sqrt();
    assert!(
        (limit - expected).abs() < 1e-12 * expected,
        "limit {limit:e} vs quadratic bound {expected:e}"
    );

    let step = flow.step(&control, 1.0e9, None, None).unwrap();
    assert!(
        step.dt <= limit + 1e-12,
        "dt {:e} exceeds limit {limit:e}",
        step.dt
    );
    assert!(
        step.max_speed > 0.0,
        "the body force must accelerate the fluid"
    );
    assert!(
        step.courant <= control.max_courant + 1e-9,
        "post-step Courant {} exceeds {}",
        step.courant,
        control.max_courant
    );
    assert!(
        step.max_divergence < 1.0e-8,
        "post-projection divergence {:e} is too large",
        step.max_divergence
    );
}

#[test]
fn stiff_body_force_still_clamps_and_stays_finite() {
    let grid = Grid2D::square(1.0, 16).unwrap();
    let config = FlowConfig::new(0.0)
        .with_body_force([1.0e6, 0.0])
        .with_pressure_tolerance(1.0e-10);
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    let control = CflControl::new(0.5);
    let limit = flow.stable_dt(&control).unwrap();
    assert!(limit.is_finite() && limit > 0.0);
    let step = flow.step(&control, 1.0e9, None, None).unwrap();
    assert!(step.dt <= limit + 1e-15);
    assert!(flow.velocity().x.max_abs().is_finite());
    assert!(flow.velocity().y.max_abs().is_finite());
    assert!(step.max_divergence.is_finite());
    assert!(step.courant <= control.max_courant + 1e-9);
}

#[test]
fn relative_residual_without_divergence_is_rejected_and_leaves_state_unchanged() {
    let grid = Grid2D::square(1.0, 16).unwrap();
    // Loose relative residual with a very tight absolute divergence gate: the
    // Poisson solve accepts its relative residual, but the projection error is
    // far above the absolute tolerance and must be rejected.
    let config = FlowConfig::new(0.0)
        .with_body_force([1.0e4, 0.0])
        .with_pressure_tolerance(1.0e-2)
        .with_divergence_tolerance(1.0e-10);
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    let control = CflControl::new(0.5);
    let before_velocity = flow.velocity().clone();
    let result = flow.step(&control, 1.0e9, None, None);
    match result {
        Err(FlowError::DivergenceExceeded {
            max_divergence,
            tolerance,
        }) => {
            assert!(
                max_divergence > tolerance,
                "{max_divergence:e} vs {tolerance:e}"
            );
            assert!(max_divergence.is_finite());
        }
        other => panic!("expected DivergenceExceeded, got {other:?}"),
    }
    assert_eq!(flow.time(), 0.0, "a rejected step must not advance time");
    assert_eq!(
        flow.velocity(),
        &before_velocity,
        "a rejected step must not change the state"
    );
}

#[test]
fn buoyancy_at_rest_is_included_in_the_stability_bound() {
    let grid = Grid2D::square(1.0, 16).unwrap();
    let config = FlowConfig::new(0.0).with_buoyancy(Buoyancy::new([0.0, -10.0], 1.0, 0.0));
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let temperature = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    let control = CflControl::new(0.5);
    // beta * (T - T_ref) * |g| = 10 m/s^2; the quadratic bound is
    // sqrt(max_courant * cell / (2 a)).
    let cell = grid.dx().min(grid.dy());
    let expected = (control.max_courant * cell / 20.0).sqrt();
    let by_hand = flow
        .stable_dt_with_temperature(&control, Some(&temperature))
        .expect("buoyancy at rest has a finite limit");
    assert!(
        (by_hand - expected).abs() < 1e-12 * expected,
        "{by_hand:e} vs {expected:e}"
    );
    let step = flow
        .step(&control, 1.0e9, Some(&temperature), None)
        .unwrap();
    assert!(step.dt <= expected + 1e-12);
    assert!(
        step.courant <= control.max_courant + 1e-9,
        "{}",
        step.courant
    );
    assert!(step.max_divergence < 1.0e-8, "{:e}", step.max_divergence);
    // After the step the flow remembers the buoyant bound for plain stable_dt.
    let remembered = flow.stable_dt(&control).expect("remembered buoyancy bound");
    assert!(remembered.is_finite() && remembered > 0.0);
}
