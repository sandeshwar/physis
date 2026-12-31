//! Regression checks of molecule inventories and the residence-time integral.
use physis_reaction::spatial::{SpatialGrid, SpatialSsa, WallSide};
use physis_reaction::spatial3d::{SpatialGrid3, SpatialSsa3, WallSide3};
use physis_reaction::{
    Grid1D, HybridBridge, MichaelisMenten, ReactionNetwork, ReactionSpec, Rng, Wall, exponential,
    gillespie_direct, tau_leap,
};
use physis_space::{Cell, Cell3};

fn one_species() -> ReactionNetwork {
    ReactionNetwork::new(["A"]).unwrap()
}

#[test]
fn neighbours_cannot_spend_the_same_molecule_twice() {
    let grid = Grid1D::new(3, 1., 1., 1.).unwrap();
    for (threshold, seed) in [(64, 9), (0, 0), (1, 7)] {
        let mut solver = HybridBridge::new(
            one_species(),
            grid,
            &[vec![0], vec![1], vec![0]],
            threshold,
            seed,
        )
        .unwrap();
        for _ in 0..64 {
            let step = solver.step(0.5).unwrap();
            assert_eq!((step.total_before, step.total_after), (1, 1));
            assert_eq!(solver.species_totals(), vec![1]);
        }
    }
}

#[test]
fn a_received_molecule_cannot_hop_twice_in_one_step() {
    let grid = Grid1D::new(4, 1., 1., 1.).unwrap();
    for threshold in [0, 32, 128] {
        let mut solver = HybridBridge::new(
            ReactionNetwork::new(["A", "B"]).unwrap(),
            grid,
            &[vec![64, 0], vec![0, 0], vec![0, 0], vec![0, 64]],
            threshold,
            13,
        )
        .unwrap();
        solver.step(0.5).unwrap();
        assert_eq!(solver.species_totals(), vec![64, 64]);
        assert!(solver.counts()[1][0] > 0);
        assert!(solver.counts()[2][1] > 0);
        assert_eq!(solver.counts()[1][1], 0);
        assert_eq!(solver.counts()[2][0], 0);
        solver.step(0.5).unwrap();
        assert_eq!(solver.species_totals(), vec![64, 64]);
    }
}

#[test]
fn elementary_propensities_use_distinct_molecules_and_group_split_terms() {
    for left in [vec![("A", 2.)], vec![("A", 1.), ("A", 1.)]] {
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(ReactionSpec::new("pair", left, [("B", 1.)]))
            .unwrap();
        for (n, expected) in [(0, 0.), (1, 0.), (2, 2.), (3, 6.)] {
            assert_eq!(net.propensities(&[n, 0], 1.).unwrap(), vec![expected]);
            assert_eq!(net.propensities(&[n, 0], 2.).unwrap(), vec![expected / 2.]);
            let run = gillespie_direct(&net, &[n, 0], 1., 100., 2, &mut Rng::from_seed(1)).unwrap();
            assert!(run.absorbing);
            assert_eq!(run.final_counts(), &[n % 2, n / 2]);
        }
    }
    let mut net = ReactionNetwork::new(["A", "B", "C"]).unwrap();
    net.add_reaction(ReactionSpec::new(
        "pair",
        [("A", 1.), ("B", 1.)],
        [("C", 1.)],
    ))
    .unwrap();
    assert_eq!(net.propensities(&[2, 2, 0], 1.).unwrap(), vec![4.]);
}

#[test]
fn an_absent_catalyst_disables_even_a_saturated_reaction() {
    let mut net = ReactionNetwork::new(["A", "B", "E"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("cat", [("A", 1.), ("E", 1.)], [("B", 1.), ("E", 1.)])
            .with_law(MichaelisMenten::new(2., 1.)),
    )
    .unwrap();
    let mut counts = [1, 0, 0];
    assert_eq!(net.propensities(&counts, 1.).unwrap(), vec![0.]);
    assert!(net.apply_event(&mut counts, 0).is_err());
    assert_eq!(counts, [1, 0, 0]);
    counts[2] = 1;
    assert_eq!(net.propensities(&counts, 1.).unwrap(), vec![1.]);
    net.apply_event(&mut counts, 0).unwrap();
    assert_eq!(counts, [0, 1, 1]);
}

#[test]
fn a_leap_cannot_consume_the_last_required_catalyst() {
    let mut net = one_species();
    net.add_reaction(ReactionSpec::new("decay", [("A", 2.)], [("A", 1.)]))
        .unwrap();
    let run = tau_leap(&net, &[2], 1., 10., 2., &mut Rng::from_seed(1)).unwrap();
    assert_eq!(run.final_counts(), &[1]);
}

#[test]
fn a_reservoir_injects_into_an_unallocated_face() {
    let grid = SpatialGrid3::uniform(1, 1, 1, 1., 1.).unwrap();
    let solve = |initialize| {
        let mut solver = SpatialSsa3::new(one_species(), grid.clone(), 1).unwrap();
        if initialize {
            solver.seed_all(&[0]).unwrap();
        }
        solver
            .set_wall(WallSide3::Left, Wall::permeable(1, 100., 1.))
            .unwrap();
        solver.step(1.).unwrap()
    };
    let fresh = solve(false);
    assert_eq!(fresh, solve(true));
    assert!(fresh.wall_inflow[0] > 0);
    // Seed a single site on a longer boundary. The rest is outside its halo.
    let grid = SpatialGrid::uniform(10, 6, 1., 1., 0.).unwrap();
    let mut solver = SpatialSsa::new(one_species(), grid, 1).unwrap();
    solver.seed(Cell::new(0, 5), &[1]).unwrap();
    solver
        .set_wall(WallSide::Top, Wall::permeable(1, 100., 1.))
        .unwrap();
    solver.step(1.).unwrap();
    for x in 0..10 {
        assert!(solver.total(Cell::new(x, 5)) > 0);
    }
    assert!(solver.allocated_slots() < 60);
}

#[test]
fn integrate_up_to_the_wall_event_before_removing_a_molecule() {
    let grid = SpatialGrid::uniform(1, 1, 1., 1., 0.).unwrap();
    let mut solver = SpatialSsa::new(one_species(), grid, 1).unwrap();
    solver.seed(Cell::new(0, 0), &[1]).unwrap();
    solver
        .set_wall(WallSide::Left, Wall::permeable(1, 0., 1.))
        .unwrap();
    // The 3D wall acts through the half cell: 1/2 + 1/(2 D) = 1.
    let grid = SpatialGrid3::uniform(1, 1, 1, 1., 1.).unwrap();
    let mut solver3 = SpatialSsa3::new(one_species(), grid, 1).unwrap();
    solver3.seed_all(&[1]).unwrap();
    solver3
        .set_wall(WallSide3::Left, Wall::permeable(1, 0., 2.))
        .unwrap();
    let expected = exponential(&mut Rng::from_seed(1), 1.) / 10.;
    assert_eq!(solver.step(10.).unwrap().wall_outflow, vec![1]);
    assert_eq!(solver3.step(10.).unwrap().wall_outflow, vec![1]);
    assert_eq!(solver.mean_counts(Cell::new(0, 0)).unwrap(), vec![expected]);
    assert_eq!(
        solver3.mean_counts(Cell3::new(0, 0, 0)).unwrap(),
        vec![expected]
    );
}

#[test]
fn an_empty_continuum_cell_receives_the_reservoir_flux() {
    // In series with the half cell, 1/0.5 + 1/(2 D) = 1/0.25: the flux into an
    // empty cell is 200/s, then 0.25 (800 - 50) = 187.5/s.
    let grid = SpatialGrid3::uniform(1, 1, 1, 1., 0.25).unwrap();
    let mut solver = SpatialSsa3::with_threshold(one_species(), grid, 1, 1).unwrap();
    solver
        .set_wall(WallSide3::Left, Wall::permeable(1, 800., 0.5))
        .unwrap();
    assert_eq!(solver.step(0.25).unwrap().totals_after, vec![50]);
    assert_eq!(solver.tau_step(0.25).unwrap().totals_after, vec![96]);
    let grid = SpatialGrid::uniform(1, 1, 1., 1., 0.).unwrap();
    let mut solver = SpatialSsa::with_threshold(one_species(), grid, 1, 1).unwrap();
    solver
        .set_wall(WallSide::Left, Wall::permeable(1, 100., 1.))
        .unwrap();
    assert_eq!(solver.step(0.5).unwrap().totals_after, vec![50]);
}
