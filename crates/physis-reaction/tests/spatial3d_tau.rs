//! Measured acceptance tests for the 3D spatial tau-leaping solver.
//!
//! Every test states its bound in the name and prints the measured numbers, so
//! `cargo test -p physis-reaction --test spatial3d_tau -- --nocapture` doubles
//! as the evidence log for the speedup, accuracy and conservation quoted in
//! the module docs.

use std::time::Instant;

use physis_reaction::bridge::Wall;
use physis_reaction::spatial3d::{Diffusivity, SpatialGrid3, SpatialSsa3, WallSide3};
use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};
use physis_space::Cell3;

const SEED: u64 = 0x7A0_3A11;
/// A threshold high enough that no cell ever leaves the stochastic regime, so
/// the exact run is pure Gillespie and the tau run is pure tau-leaping.
const HIGH_THRESHOLD: u64 = u64::MAX;

fn tissue_network(decay: f64) -> ReactionNetwork {
    let mut net = ReactionNetwork::new(["O2", "CO2"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("respiration", [("O2", 1.0)], [("CO2", 1.0)])
            .with_law(MassAction::new(decay)),
    )
    .unwrap();
    net
}

fn tissue_grid() -> SpatialGrid3 {
    // A 5 × 2 × 2 slab of unit cubes; O2 diffuses, CO2 is inert, so only O2
    // hops. The source is a permeable capillary wall on the x = 0 face.
    SpatialGrid3::new(5, 2, 2, 1.0, Diffusivity::PerSpecies(vec![1.0, 0.0])).unwrap()
}

fn all_cells(grid: &SpatialGrid3) -> Vec<Cell3> {
    (0..grid.cells()).map(|i| grid.cell_of(i)).collect()
}

fn mean_o2(solver: &SpatialSsa3, grid: &SpatialGrid3) -> f64 {
    let cells = all_cells(grid);
    let sum: f64 = cells
        .iter()
        .map(|cell| solver.mean_counts(*cell).unwrap()[0])
        .sum();
    sum / cells.len() as f64
}

/// Steady-state mean O2 from the threshold-1 continuum reference solver.
fn continuum_mean_o2(net: &ReactionNetwork, grid: &SpatialGrid3, t_end: f64) -> f64 {
    let mut continuum = SpatialSsa3::with_threshold(net.clone(), grid.clone(), SEED, 1).unwrap();
    continuum.seed_cells(&all_cells(grid), &[0, 0]).unwrap();
    continuum
        .set_wall(WallSide3::Left, Wall::permeable(2, 1000.0, 1.0))
        .unwrap();
    // The continuum sweep updates cells in place, so its sequential error is
    // O(dt); a small reference step converges to the analytic fixed point.
    continuum.run(t_end, 0.01).unwrap();
    all_cells(grid)
        .iter()
        .map(|cell| continuum.counts(*cell).unwrap()[0] as f64)
        .sum::<f64>()
        / grid.cells() as f64
}

#[test]
fn tissue_slab_tau_leap_matches_continuum_inside_5_percent_and_beats_exact_ssa() {
    let decay = 0.4;
    let dt = 0.1;
    let burn_in = 30.0;
    let window = 20.0;
    let net = tissue_network(decay);
    let grid = tissue_grid();
    let cells = all_cells(&grid);
    let wall = Wall::permeable(2, 1000.0, 1.0);

    let mut tau =
        SpatialSsa3::with_threshold(net.clone(), grid.clone(), SEED, HIGH_THRESHOLD).unwrap();
    tau.seed_cells(&cells, &[0, 0]).unwrap();
    tau.set_wall(WallSide3::Left, wall.clone()).unwrap();

    let mut ssa =
        SpatialSsa3::with_threshold(net.clone(), grid.clone(), SEED, HIGH_THRESHOLD).unwrap();
    ssa.seed_cells(&cells, &[0, 0]).unwrap();
    ssa.set_wall(WallSide3::Left, wall.clone()).unwrap();

    let continuum = continuum_mean_o2(&net, &grid, burn_in + window);

    let tau_started = Instant::now();
    tau.run_tau(burn_in, dt).unwrap();
    tau.reset_statistics();
    let tau_report = tau.run_tau(burn_in + window, dt).unwrap();
    let tau_elapsed = tau_started.elapsed();

    let ssa_started = Instant::now();
    ssa.run(burn_in, dt).unwrap();
    ssa.reset_statistics();
    let ssa_report = ssa.run(burn_in + window, dt).unwrap();
    let ssa_elapsed = ssa_started.elapsed();

    let tau_mean = mean_o2(&tau, &grid);
    let ssa_mean = mean_o2(&ssa, &grid);
    let tau_error = (tau_mean - continuum).abs() / continuum;
    let ssa_error = (ssa_mean - continuum).abs() / continuum;
    let speedup = ssa_elapsed.as_secs_f64() / tau_elapsed.as_secs_f64().max(1e-9);
    eprintln!(
        "3D tau tissue slab: tau mean O2={tau_mean:.2}, exact SSA mean={ssa_mean:.2}, \
         continuum={continuum:.2} (tau error {:.2}%, SSA error {:.2}%); \
         tau={tau_elapsed:?}, SSA={ssa_elapsed:?}, speedup={speedup:.1}x; \
         tau reactions={} hops={} wall net={}, SSA reactions={} hops={} wall net={}",
        100.0 * tau_error,
        100.0 * ssa_error,
        tau_report.reaction_events(),
        tau_report.hop_events(),
        tau_report.wall_inflow().iter().sum::<u64>() as i64
            - tau_report.wall_outflow().iter().sum::<u64>() as i64,
        ssa_report.reaction_events(),
        ssa_report.hop_events(),
        ssa_report.wall_inflow().iter().sum::<u64>() as i64
            - ssa_report.wall_outflow().iter().sum::<u64>() as i64,
    );

    assert!(
        tau_error < 0.05,
        "tau mean O2 {tau_mean} is {:.2}% from the continuum value {continuum}",
        100.0 * tau_error
    );
    // About four times faster on an idle machine; the limit leaves room for a
    // busy one.
    assert!(
        tau_elapsed * 2 < ssa_elapsed,
        "tau-leaping ({tau_elapsed:?}) should be at least 2x faster than exact SSA \
         ({ssa_elapsed:?})"
    );

    // Exact integer conservation through the permeable-wall ledger.
    assert!(tau_report.steps.iter().all(|step| step.balance_holds()));
    assert!(tau_report.molecule_balance_holds());
    assert!(
        tau_report.wall_inflow().iter().sum::<u64>() > 0
            && tau_report.wall_outflow().iter().sum::<u64>() > 0
    );

    let before = tau_report.totals_start.iter().sum::<u64>();
    let after = tau_report.totals_end.iter().sum::<u64>();
    let inflow: u64 = tau_report.wall_inflow().iter().sum();
    let outflow: u64 = tau_report.wall_outflow().iter().sum();
    assert_eq!(
        after + outflow,
        before + inflow,
        "tau-leap run must close the integer ledger exactly"
    );
}

#[test]
fn tau_leap_conserves_integers_and_keeps_the_wall_ledger() {
    let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("convert", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
    )
    .unwrap();
    let grid = SpatialGrid3::uniform(4, 2, 2, 1.0, 0.5).unwrap();
    let mut solver = SpatialSsa3::with_threshold(net, grid.clone(), SEED, HIGH_THRESHOLD).unwrap();
    solver.seed_cells(&all_cells(&grid), &[200, 0]).unwrap();
    solver
        .set_wall(WallSide3::Left, Wall::permeable(2, 100.0, 1.0))
        .unwrap();
    solver.run_tau(5.0, 0.05).unwrap();
    let report = solver.run_tau(10.0, 0.05).unwrap();

    for step in &report.steps {
        assert_eq!(
            step.total_molecules_after() + step.wall_outflow_total(),
            step.total_molecules_before() + step.wall_inflow_total(),
            "step at t={} broke the integer wall ledger",
            step.start_time
        );
    }
    assert!(report.molecule_balance_holds());
    assert!(report.wall_inflow()[0] > 0 && report.wall_outflow()[0] > 0);
    assert!(report.reaction_events() > 0 && report.hop_events() > 0);
    assert!(solver.total_molecules() > 0);
}

#[test]
fn tau_limit_bounds_relative_change_and_diffusion_stability() {
    let net = tissue_network(0.4);
    let pure_grid = SpatialGrid3::uniform(2, 1, 1, 1.0, 0.0).unwrap();
    let mut pure =
        SpatialSsa3::with_threshold(net.clone(), pure_grid, SEED, HIGH_THRESHOLD).unwrap();
    pure.seed(Cell3::new(0, 0, 0), &[1000, 0]).unwrap();
    let reaction_bound = pure.tau_limit(1.0).unwrap();
    // First-order decay: the bound is eps / k = 0.03 / 0.4.
    assert!(
        (reaction_bound - 0.03 / 0.4).abs() < 1e-12,
        "reaction bound {reaction_bound} should equal 0.075"
    );

    // One hopping face consumes at 1·n per second and tightens the bound.
    let diffusive_grid =
        SpatialGrid3::new(2, 1, 1, 1.0, Diffusivity::PerSpecies(vec![1.0, 0.0])).unwrap();
    let mut diffusive =
        SpatialSsa3::with_threshold(net, diffusive_grid, SEED, HIGH_THRESHOLD).unwrap();
    diffusive.seed(Cell3::new(0, 0, 0), &[1000, 0]).unwrap();
    let bound = diffusive.tau_limit(1.0).unwrap();
    assert!(bound > 0.0 && bound < reaction_bound);
    assert!(
        bound <= 1.0 / 6.0,
        "explicit 3D diffusion stability h²/(6D) = 1/6, got {bound}"
    );
    assert!(diffusive.tau_limit(0.001).unwrap() <= 0.001);
}

#[test]
fn tau_leap_handles_the_hybrid_threshold_and_conserves() {
    let net = tissue_network(1.0);
    let grid = SpatialGrid3::uniform(4, 2, 2, 1.0, 0.25).unwrap();
    let mut solver = SpatialSsa3::with_threshold(net, grid.clone(), SEED, 100).unwrap();
    for (index, cell) in all_cells(&grid).into_iter().enumerate() {
        let counts = if index % 2 == 0 { [400, 0] } else { [4, 0] };
        solver.seed(cell, &counts).unwrap();
    }
    let report = solver.run_tau(20.0, 0.1).unwrap();
    assert!(report.conserved(), "integer total must be exact every step");
    assert!(
        report.region_flips() > 0,
        "cells should cross the threshold"
    );
    assert!(report.continuum_firings() > 0);
    assert!(report.reaction_events() > 0);
    assert!(report.hop_events() > 0);
}
