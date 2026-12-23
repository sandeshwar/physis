//! Flow stability: the step is clamped to the same advection-plus-diffusion
//! Courant limit the scalar solver uses, with `ν` as the diffusivity.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{AdvectionDiffusion, CflControl, FaceVector2D, Grid2D};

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
