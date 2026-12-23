//! Brinkman penalization drives the immersed-body velocity to zero.
//!
//! A uniform periodic stream flows past a stationary disk. One step relaxes the
//! face velocity on the body by `exp(-dt/η)` per penalization pass, so the
//! residual slip must fall monotonically as the penalty time `η` shrinks and
//! approach zero. The test tabulates the effective slip velocity.

use physis_discir::flow::{Brinkman, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D, Region};

fn slip_for(penalty_time: f64) -> f64 {
    let grid = Grid2D::square(1.0, 32).unwrap();
    let body = Region::disk(&grid, [0.5, 0.5], 0.1);
    let config = FlowConfig::new(1.0e-3)
        .with_brinkman(Brinkman::new(penalty_time))
        .with_bounds(FlowBounds::periodic());
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_velocity_fn(|_, _| [0.2, 0.0]);
    // A short fixed step so the exponential relaxation is resolved.
    let step = flow
        .step(&CflControl::default(), 1.0e-4, None, Some(&body))
        .unwrap();
    step.slip_speed
}

#[test]
fn slip_vanishes_as_the_penalty_goes_to_zero() {
    let penalties = [1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5];
    let slips: Vec<f64> = penalties.iter().map(|eta| slip_for(*eta)).collect();
    for (eta, slip) in penalties.iter().zip(&slips) {
        println!("penalty η = {eta:.0e} s -> effective slip {slip:.3e} m/s");
    }
    for window in slips.windows(2) {
        assert!(
            window[1] < window[0],
            "slip must decrease with the penalty time: {window:?}"
        );
    }
    assert!(
        *slips.last().unwrap() < 1.0e-3,
        "the stiffest penalty still leaks {:.3e} m/s",
        slips.last().unwrap()
    );
    // Over four decades of penalty time the slip falls by more than four
    // orders of magnitude.
    assert!(*slips.last().unwrap() < 1.0e-4 * slips[0]);
}
