//! Production 3D momentum defaults: limited second-order advection, the
//! body-force/buoyancy-aware stability bound, and absolute divergence
//! acceptance.

use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, FlowError3D, IncompressibleFlow3D};
use physis_discir::{AdvectionScheme, CflControl3D, Grid3D};

#[test]
fn the_3d_default_is_the_tvd_limited_upwind_scheme() {
    assert_eq!(
        FlowConfig3D::new(0.1).advection,
        AdvectionScheme::LimitedSecondOrderUpwind,
        "production runtime and GPU build their configs with the limited scheme; the library default must match"
    );
}

fn sharp_front_run(scheme: Option<AdvectionScheme>, steps: usize) -> Vec<f64> {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 0.1, 0.1, 32, 2, 2).unwrap();
    let mut config = FlowConfig3D::new(0.0).with_bounds(FlowBounds3D::periodic());
    if let Some(scheme) = scheme {
        config = config.with_advection(scheme);
    }
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    flow.set_velocity_fn(|x, _, _| {
        if x < 0.5 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 0.0]
        }
    });
    let cfl = CflControl3D::new(0.5);
    let mut last = vec![0.0; 33];
    for _ in 0..steps {
        let prediction = flow.predict_velocity(&cfl, 1.0e9, None, None).unwrap();
        last = (0..=32)
            .map(|i| prediction.velocity.x.value(i as isize, 0, 0))
            .collect();
        flow.set_velocity(prediction.velocity);
    }
    last
}

#[test]
fn default_advection_matches_the_explicit_limited_scheme_not_the_unrestricted_one() {
    let default = sharp_front_run(None, 1);
    let limited = sharp_front_run(Some(AdvectionScheme::LimitedSecondOrderUpwind), 1);
    let unlimited = sharp_front_run(Some(AdvectionScheme::SecondOrderUpwind), 1);
    let max_diff = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    };
    assert_eq!(
        max_diff(&default, &limited),
        0.0,
        "the default must be exactly the limited scheme"
    );
    let difference = max_diff(&default, &unlimited);
    assert!(
        difference > 1.0e-4,
        "the unrestricted scheme must differ on a sharp front, got {difference:e}"
    );
}

#[test]
fn body_force_at_rest_has_a_finite_3d_step_and_reports_post_step_courant() {
    let grid = Grid3D::cube(1.0, 8).unwrap();
    let config = FlowConfig3D::new(0.0).with_body_force([1.0, 0.0, 0.0]);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let control = CflControl3D::new(0.5);
    let limit = flow
        .stable_dt(&control)
        .expect("a 3D body force at rest must have a finite limit");
    let cell = grid.dx().min(grid.dy()).min(grid.dz());
    let expected = (control.max_courant * cell / 2.0).sqrt();
    assert!(
        (limit - expected).abs() < 1e-12 * expected,
        "{limit:e} vs {expected:e}"
    );
    let step = flow.step(&control, 1.0e9, None, None).unwrap();
    assert!(step.dt <= limit + 1e-12);
    assert!(step.max_speed > 0.0);
    assert!(
        step.courant <= control.max_courant + 1e-9,
        "{}",
        step.courant
    );
    assert!(step.max_divergence < 1.0e-8, "{:e}", step.max_divergence);
}

#[test]
fn three_d_stiff_rhs_is_rejected_on_absolute_divergence_and_leaves_state_unchanged() {
    let grid = Grid3D::cube(1.0, 8).unwrap();
    let config = FlowConfig3D::new(0.0)
        .with_body_force([1.0e4, 0.0, 0.0])
        .with_pressure_tolerance(1.0e-2)
        .with_divergence_tolerance(1.0e-10);
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    let control = CflControl3D::new(0.5);
    let before = flow.velocity().clone();
    match flow.step(&control, 1.0e9, None, None) {
        Err(FlowError3D::DivergenceExceeded {
            max_divergence,
            tolerance,
        }) => {
            assert!(max_divergence > tolerance);
            assert!(max_divergence.is_finite());
        }
        other => panic!("expected DivergenceExceeded, got {other:?}"),
    }
    assert_eq!(flow.time(), 0.0);
    assert_eq!(flow.velocity(), &before);
}
