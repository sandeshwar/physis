//! Open-domain momentum closure: boundary pressure and net boundary momentum
//! are explicit terms of the 2D and 3D ledgers, and the 3D outlet is a local
//! Dirichlet pressure outlet rather than a uniform flux shift.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{CflControl, CflControl3D, Grid2D, Grid3D};

#[test]
fn two_dimensional_open_channel_momentum_budget_closes() {
    let grid = Grid2D::new(0.0, 0.0, 2.0, 1.0, 32, 16).unwrap();
    let config = FlowConfig::new(0.01)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(0.1)
        .with_pressure_tolerance(1.0e-12);
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    // The inlet boundary face is held from the initial state, so the budget
    // starts with the inlet half-cell momentum and has no startup jump.
    assert!(flow.momentum()[0] > 0.0, "inlet boundary momentum missing");
    let run = flow.run(&CflControl::default(), 2.0, 1.0e9).unwrap();
    println!("{}", run.momentum);
    assert!(
        run.momentum.inflow[0] > 0.0 && run.momentum.outflow[0] > 0.0,
        "open channel must carry momentum through both boundaries"
    );
    assert!(
        run.momentum.residual_relative() < 1.0e-10,
        "open-channel relative residual {:.3e}",
        run.momentum.residual_relative()
    );
}

#[test]
fn two_dimensional_developed_channel_budget_closes() {
    let grid = Grid2D::new(0.0, 0.0, 2.0, 1.0, 32, 24).unwrap();
    let config = FlowConfig::new(0.01)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(0.1)
        .with_pressure_tolerance(1.0e-12);
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_velocity_fn(|_, _| [0.1, 0.0]);
    let run = flow.run(&CflControl::default(), 5.0, 1.0e9).unwrap();
    assert!(
        run.momentum.residual_relative() < 1.0e-10,
        "developed-channel residual {:.3e}",
        run.momentum.residual_relative()
    );
}

#[test]
fn three_dimensional_open_channel_momentum_budget_closes() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 16, 16, 4).unwrap();
    let config = FlowConfig3D::new(0.1)
        .with_body_force([1.0, 0.0, 0.0])
        .with_bounds(FlowBounds3D::inflow_outflow())
        .with_inflow_velocity(1.0 / 1.2);
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    let run = flow.run(&CflControl3D::default(), 2.0, 1.0e9).unwrap();
    println!("{}", run.momentum);
    assert!(
        run.momentum.inflow[0] > 0.0 && run.momentum.outflow[0] > 0.0,
        "3D open channel must carry momentum through both boundaries"
    );
    assert!(
        run.momentum.residual_relative() < 1.0e-9,
        "3D open-channel relative residual {:.3e}",
        run.momentum.residual_relative()
    );
}

#[test]
fn three_dimensional_outlet_pressure_corrects_the_outlet_profile_locally() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 16, 16, 4).unwrap();
    let config = FlowConfig3D::new(0.01)
        .with_bounds(FlowBounds3D::inflow_outflow())
        .with_inflow_velocity(0.1);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    // A non-uniform x-velocity profile with a sharp jump near the outlet makes
    // the outlet flux differ from the inlet flux. A local Dirichlet pressure
    // outlet corrects each outlet face differently; the old uniform global
    // flux shift would move every outlet face by the same increment.
    flow.set_velocity_fn(|x, y, _| {
        let base = 0.1 * (1.0 + 0.5 * (std::f64::consts::PI * (y - 0.5)).sin());
        if x > 1.99 {
            [base, 0.0, 0.0]
        } else {
            [base * 1.2, 0.0, 0.0]
        }
    });
    let cfl = CflControl3D::default();
    for _ in 0..5 {
        flow.step(&cfl, 1.0e9, None, None).unwrap();
    }
    let nx = grid.nx() as isize;
    let deltas: Vec<f64> = (0..grid.ny())
        .map(|j| {
            flow.velocity().x.value(nx, j as isize, 0)
                - flow.velocity().x.value(nx - 1, j as isize, 0)
        })
        .collect();
    let lo = deltas.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = deltas.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        hi - lo > 1.0e-6,
        "outlet correction is uniform ({lo:e}..{hi:e}); expected a local pressure outlet"
    );
    assert!(
        flow.velocity().divergence().max_abs() < 1.0e-9,
        "outlet divergence {:.3e}",
        flow.velocity().divergence().max_abs()
    );
}
