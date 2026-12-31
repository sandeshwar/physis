//! Sparse 2D/3D reaction and wall accounting.
use physis_reaction::spatial::{SpatialGrid, SpatialSsa, WallSide};
use physis_reaction::spatial3d::{SpatialGrid3, SpatialSsa3, WallSide3};
use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec, Wall};
use physis_space::{Cell, Cell3};

#[test]
fn competing_tau_channels_cannot_consume_the_last_catalyst() {
    let mut net = ReactionNetwork::new(["A"]).unwrap();
    for name in ["one", "two"] {
        net.add_reaction(ReactionSpec::new(name, [("A", 2.)], [("A", 1.)]))
            .unwrap();
    }
    let grid = SpatialGrid3::uniform(1, 1, 1, 1., 0.).unwrap();
    // Seed 68 draws a firing in each channel during the same leap.
    // After one firing the remaining molecule cannot form another pair.
    let mut solver = SpatialSsa3::new(net, grid, 68).unwrap();
    solver.seed_all(&[2]).unwrap();
    let report = solver.tau_step(1.).unwrap();
    assert_eq!(report.events_by_reaction.iter().sum::<u64>(), 1);
    assert_eq!(report.totals_after, [1]);
}

// First step: A diffuses into the halo, forcing a sparse expansion.
// The reaction, W wall and C diffusion each accrue 0.625 of a molecule,
// enough for a whole transfer on step two when the carry survives.
fn frontier_setup(permeability: f64) -> (ReactionNetwork, Wall) {
    let mut net = ReactionNetwork::new(["A", "B", "W", "C"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("decay", [("A", 1.)], [("B", 1.)]).with_law(MassAction::new(0.625)),
    )
    .unwrap();
    let wall = Wall::Permeable {
        outside: vec![0., 0., 5., 0.],
        permeability: vec![0., 0., permeability, 0.],
    };
    (net, wall)
}

#[test]
fn growing_the_sparse_frontier_preserves_reaction_wall_and_edge_residuals() {
    let (net, wall) = frontier_setup(1.);
    let grid = SpatialGrid::uniform(6, 1, 1., 1., 1.).unwrap();
    let mut solver = SpatialSsa::with_threshold(net, grid, 1, 1).unwrap();
    solver.seed(Cell::new(0, 0), &[8, 0, 0, 5]).unwrap();
    solver.set_wall(WallSide::Left, wall).unwrap();
    solver.step(0.125).unwrap();
    let step = solver.step(0.125).unwrap();
    assert_eq!(step.totals_after, [7, 1, 1, 5]);
    assert_eq!(step.wall_inflow, [0, 0, 1, 0]);
    assert_eq!(solver.counts(Cell::new(1, 0)).unwrap()[3], 1);
}

#[test]
fn growing_the_sparse_frontier_preserves_reaction_wall_and_edge_residuals_in_3d() {
    // Behind a half cell of conductance 2 D / h = 2, this also passes 1.
    let (net, wall) = frontier_setup(2.);
    let grid = SpatialGrid3::uniform(6, 1, 1, 1., 1.).unwrap();
    let mut solver = SpatialSsa3::with_threshold(net, grid, 1, 1).unwrap();
    solver.seed(Cell3::new(0, 0, 0), &[8, 0, 0, 5]).unwrap();
    solver.set_wall(WallSide3::Left, wall).unwrap();
    solver.step(0.125).unwrap();
    let step = solver.step(0.125).unwrap();
    assert_eq!(step.totals_after, [7, 1, 1, 5]);
    assert_eq!(step.wall_inflow, [0, 0, 1, 0]);
    assert_eq!(solver.counts(Cell3::new(1, 0, 0)).unwrap()[3], 1);
}

#[test]
fn changing_one_reservoir_preserves_fractional_inflow_on_the_other() {
    let grid = SpatialGrid::uniform(2, 1, 1., 1., 0.).unwrap();
    let mut solver =
        SpatialSsa::with_threshold(ReactionNetwork::new(["A"]).unwrap(), grid, 1, 1).unwrap();
    solver
        .set_wall(WallSide::Left, Wall::permeable(1, 1., 1.))
        .unwrap();
    assert_eq!(solver.step(0.5).unwrap().wall_inflow, [0]);
    solver
        .set_wall(WallSide::Right, Wall::permeable(1, 2., 1.))
        .unwrap();
    assert_eq!(solver.step(0.5).unwrap().wall_inflow, [2]);
    solver
        .set_wall(WallSide::Right, Wall::permeable(1, 5., 1.))
        .unwrap();
    assert_eq!(solver.step(0.5).unwrap().wall_inflow, [2]);
}

#[test]
fn a_3d_reservoir_can_be_replaced_without_reseeding() {
    // Each wall in series with its half cell passes a quarter of its drop.
    let grid = SpatialGrid3::uniform(2, 1, 1, 1., 0.25).unwrap();
    let mut solver =
        SpatialSsa3::with_threshold(ReactionNetwork::new(["A"]).unwrap(), grid, 1, 1).unwrap();
    solver
        .set_wall(WallSide3::Left, Wall::permeable(1, 4., 0.5))
        .unwrap();
    solver
        .set_wall(WallSide3::Right, Wall::permeable(1, 0., 0.5))
        .unwrap();
    assert_eq!(solver.tau_step(0.5).unwrap().wall_inflow, [0]);
    solver
        .set_wall(WallSide3::Right, Wall::permeable(1, 8., 0.5))
        .unwrap();
    assert_eq!(solver.tau_step(0.5).unwrap().wall_inflow, [2]);
}
