//! Measured acceptance test for the hybrid threshold in the 3D spatial solver.
//!
//! On the 5×2×2 tissue slab of the tau-leap test, the exact solver
//! ([`SpatialSsa3::run`]) is swept over the hybrid threshold. A cell switches
//! to the deterministic continuum description once its total molecule count
//! reaches the threshold (`total >= threshold`), so threshold 1 is the
//! all-continuum reference and [`SpatialSsa3::new`] is pure Gillespie.
//! `cargo test -p physis-reaction --test spatial3d_threshold -- --nocapture`
//! prints the time-averaged mean O2, the spread across thresholds and the
//! wall clock, so it doubles as the evidence log.

use std::time::{Duration, Instant};

use physis_reaction::bridge::Wall;
use physis_reaction::spatial3d::{Diffusivity, SpatialGrid3, SpatialSsa3, WallSide3};
use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};
use physis_space::Cell3;

const SEED: u64 = 0x7A0_3A11;
const DECAY: f64 = 0.4;
const DT: f64 = 0.1;
const BURN_IN: f64 = 30.0;
const WINDOW: f64 = 20.0;
/// Threshold 1 puts every occupied cell in the continuum regime.
const THRESHOLDS: [u64; 3] = [1, 100, 1000];
/// Step size of the resolved continuum reference used to separate the
/// threshold's effect from the continuum bridge's `O(dt)` sequential error.
const FINE_DT: f64 = 0.01;

fn tissue_network() -> ReactionNetwork {
    let mut net = ReactionNetwork::new(["O2", "CO2"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("respiration", [("O2", 1.0)], [("CO2", 1.0)])
            .with_law(MassAction::new(DECAY)),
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

fn mean_o2_by_cell(solver: &SpatialSsa3, grid: &SpatialGrid3) -> Vec<f64> {
    all_cells(grid)
        .iter()
        .map(|cell| solver.mean_counts(*cell).unwrap()[0])
        .collect()
}

struct Measurement {
    label: String,
    mean_o2: f64,
    min_cell: f64,
    max_cell: f64,
    elapsed: Duration,
    continuum_steps: usize,
    stochastic_steps: usize,
    reactions: u64,
    hops: u64,
    continuum_firings: u64,
    region_flips: usize,
    balanced: bool,
}

/// Runs the exact solver (no tau-leaping) for one threshold. `None` means no
/// threshold at all, which is pure Gillespie SSA.
fn measure(label: &str, threshold: Option<u64>, dt: f64) -> Measurement {
    let net = tissue_network();
    let grid = tissue_grid();
    let cells = all_cells(&grid);
    let mut solver = match threshold {
        Some(threshold) => SpatialSsa3::with_threshold(net, grid.clone(), SEED, threshold).unwrap(),
        None => SpatialSsa3::new(net, grid.clone(), SEED).unwrap(),
    };
    solver.seed_cells(&cells, &[0, 0]).unwrap();
    solver
        .set_wall(WallSide3::Left, Wall::permeable(2, 1000.0, 1.0))
        .unwrap();

    let started = Instant::now();
    solver.run(BURN_IN, dt).unwrap();
    solver.reset_statistics();
    let report = solver.run(BURN_IN + WINDOW, dt).unwrap();
    let elapsed = started.elapsed();

    let per_cell = mean_o2_by_cell(&solver, &grid);
    let min_cell = per_cell.iter().copied().fold(f64::INFINITY, f64::min);
    let max_cell = per_cell.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let continuum_steps = report
        .steps
        .iter()
        .filter(|step| step.continuum_cells > 0)
        .count();
    let stochastic_steps = report
        .steps
        .iter()
        .filter(|step| step.stochastic_cells > 0)
        .count();
    Measurement {
        label: label.to_owned(),
        mean_o2: per_cell.iter().sum::<f64>() / per_cell.len() as f64,
        min_cell,
        max_cell,
        elapsed,
        continuum_steps,
        stochastic_steps,
        reactions: report.reaction_events(),
        hops: report.hop_events(),
        continuum_firings: report.continuum_firings(),
        region_flips: report.region_flips(),
        balanced: report.molecule_balance_holds(),
    }
}

#[test]
fn threshold_sweep_does_not_bias_steady_state_mean_o2() {
    let pure_ssa = measure("all stochastic", None, DT);
    let runs: Vec<Measurement> = THRESHOLDS
        .iter()
        .map(|&threshold| measure(&format!("threshold {threshold}"), Some(threshold), DT))
        .collect();
    let fine = measure("threshold 1, dt 0.01", Some(1), FINE_DT);

    eprintln!(
        "3D threshold sweep (exact solver, 5×2×2 tissue slab, burn-in {BURN_IN} s, \
         window {WINDOW} s, dt {DT} s):"
    );
    eprintln!(
        "  {:<20} mean O2 = {:>7.2} (cells {:.1}–{:.1})   wall clock = {:>8.3?}   \
         steps: {} continuum / {} stochastic; flips {}; reactions {} + continuum firings {}; \
         hops {}",
        pure_ssa.label,
        pure_ssa.mean_o2,
        pure_ssa.min_cell,
        pure_ssa.max_cell,
        pure_ssa.elapsed,
        pure_ssa.continuum_steps,
        pure_ssa.stochastic_steps,
        pure_ssa.region_flips,
        pure_ssa.reactions,
        pure_ssa.continuum_firings,
        pure_ssa.hops,
    );
    for run in &runs {
        eprintln!(
            "  {:<20} mean O2 = {:>7.2} (cells {:.1}–{:.1})   wall clock = {:>8.3?}   \
             steps: {} continuum / {} stochastic; flips {}; reactions {} + continuum firings {}; \
             hops {}   speedup {:.1}x",
            run.label,
            run.mean_o2,
            run.min_cell,
            run.max_cell,
            run.elapsed,
            run.continuum_steps,
            run.stochastic_steps,
            run.region_flips,
            run.reactions,
            run.continuum_firings,
            run.hops,
            pure_ssa.elapsed.as_secs_f64() / run.elapsed.as_secs_f64().max(1e-9),
        );
    }
    eprintln!(
        "  {:<20} mean O2 = {:>7.2}   wall clock = {:>8.3?}   \
         resolved continuum reference for the dt error",
        fine.label, fine.mean_o2, fine.elapsed,
    );

    let min = runs
        .iter()
        .map(|run| run.mean_o2)
        .fold(f64::INFINITY, f64::min);
    let max = runs
        .iter()
        .map(|run| run.mean_o2)
        .fold(f64::NEG_INFINITY, f64::max);
    let mean = runs.iter().map(|run| run.mean_o2).sum::<f64>() / runs.len() as f64;
    let spread = (max - min) / mean;
    let worst_from_ssa = runs
        .iter()
        .map(|run| (run.mean_o2 - pure_ssa.mean_o2).abs() / pure_ssa.mean_o2)
        .fold(0.0_f64, f64::max);
    let fine_error = (fine.mean_o2 - pure_ssa.mean_o2).abs() / pure_ssa.mean_o2;
    eprintln!(
        "  spread across thresholds 1/100/1000: {min:.2}–{max:.2} ({:.2}% of the mean); \
         worst offset from pure SSA {:.2}% at dt {DT}; \
         resolved continuum (dt {FINE_DT}) is within {:.2}% of pure SSA",
        100.0 * spread,
        100.0 * worst_from_ssa,
        100.0 * fine_error,
    );

    assert!(
        runs.iter().all(|run| run.balanced),
        "the integer molecule ledger must balance at every threshold"
    );
    assert!(
        spread < 0.05,
        "steady-state mean O2 varies by {:.2}% across thresholds {THRESHOLDS:?} \
         (the threshold choice is not benign at the 5% level)",
        100.0 * spread
    );
    assert!(
        fine_error < 0.05,
        "the resolved continuum reference is {:.2}% from pure SSA, so the residual \
         offset at dt {DT} is the continuum step size rather than the threshold",
        100.0 * fine_error
    );
    assert!(
        runs[0].stochastic_steps == 0 && runs[0].continuum_steps > 0,
        "threshold 1 should run entirely in the continuum regime"
    );
    assert!(
        runs[2].stochastic_steps > 0 && runs[2].continuum_steps > 0,
        "threshold 1000 should exercise the hybrid seam with both regions active"
    );
    assert!(
        runs[0].elapsed * 4 < pure_ssa.elapsed,
        "the all-continuum threshold ({:?}) should beat pure SSA ({:?}) by at least 4x",
        runs[0].elapsed,
        pure_ssa.elapsed
    );
}
