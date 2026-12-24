//! Permeable-wall acceptance tests for the 3D spatial solver.

use physis_reaction::ReactionNetwork;
use physis_reaction::bridge::Wall;
use physis_reaction::spatial3d::{SpatialGrid3, SpatialRunReport, SpatialSsa3, WallSide3};
use physis_space::Cell3;

const SEED: u64 = 0x5A11;

fn assert_integer_balance(report: &SpatialRunReport) {
    for step in &report.steps {
        assert!(
            step.balance_holds(),
            "step at t={} broke the wall ledger",
            step.start_time
        );
    }
    assert!(report.molecule_balance_holds());
}

#[test]
fn wall_transfers_are_whole_molecules_and_balance_exactly_over_1000_steps() {
    let net = ReactionNetwork::new(["O2_tissue"]).unwrap();
    let grid = SpatialGrid3::uniform(6, 1, 1, 1.0, 0.5).unwrap();
    let mut solver = SpatialSsa3::new(net, grid, SEED).unwrap();
    solver.seed(Cell3::new(3, 0, 0), &[400]).unwrap();
    solver
        .set_wall(WallSide3::Left, Wall::permeable(1, 500.0, 2.0))
        .unwrap();
    assert!(solver.wall(WallSide3::Left).is_some());
    assert!(solver.wall(WallSide3::Right).is_none());

    let report = solver.run(62.5, 0.0625).unwrap();
    assert_eq!(report.steps.len(), 1000);
    assert_integer_balance(&report);
    let inflow = report.wall_inflow()[0];
    let outflow = report.wall_outflow()[0];
    let after = report.totals_end[0];
    let before = report.totals_start[0];
    assert!(inflow > 0 && outflow > 0, "both wall directions must fire");
    assert_eq!(
        after + outflow,
        before + inflow,
        "molecule ledger must close exactly"
    );
    assert!(!report.conserved(), "an open wall must change the total");
    eprintln!(
        "3D wall: before={before} inflow={inflow} outflow={outflow} after={after}, \
         exact over {} steps",
        report.steps.len()
    );
}

#[test]
fn wall_on_z_faces_works_like_the_other_axes() {
    let net = ReactionNetwork::new(["A"]).unwrap();
    let grid = SpatialGrid3::uniform(1, 1, 6, 1.0, 0.5).unwrap();
    let mut solver = SpatialSsa3::new(net, grid, SEED).unwrap();
    solver.seed(Cell3::new(0, 0, 3), &[300]).unwrap();
    solver
        .set_wall(WallSide3::Front, Wall::permeable(1, 400.0, 2.0))
        .unwrap();
    let report = solver.run(10.0, 0.05).unwrap();
    assert_integer_balance(&report);
    assert!(
        report.wall_inflow()[0] > 0 && report.wall_outflow()[0] > 0,
        "both directions on the -z face must run"
    );
    assert!(!report.conserved());
}

#[test]
fn continuum_wall_consumes_exactly_the_net_flux() {
    let net = ReactionNetwork::new(["A"]).unwrap();
    let grid = SpatialGrid3::uniform(6, 1, 1, 1.0, 0.5).unwrap();
    let mut solver = SpatialSsa3::with_threshold(net, grid, SEED, 8).unwrap();
    solver
        .seed_cells(
            &(0..6).map(|x| Cell3::new(x, 0, 0)).collect::<Vec<_>>(),
            &[500],
        )
        .unwrap();
    solver
        .set_wall(WallSide3::Left, Wall::permeable(1, 250.0, 2.0))
        .unwrap();
    let report = solver.run(125.0, 0.125).unwrap();
    assert_eq!(report.steps.len(), 1000);
    assert!(report.steps.iter().all(|step| step.continuum_cells == 6));
    assert_integer_balance(&report);
    let before = report.totals_start[0];
    let after = report.totals_end[0];
    let inflow = report.wall_inflow()[0];
    let outflow = report.wall_outflow()[0];
    assert!(
        outflow > 0,
        "the cell starts above the reservoir and must empty through the wall"
    );
    assert_eq!(
        after + outflow,
        before + inflow,
        "continuum wall must move whole molecules with an exact ledger"
    );
    eprintln!("3D continuum wall: before={before} inflow={inflow} outflow={outflow} after={after}");
}
