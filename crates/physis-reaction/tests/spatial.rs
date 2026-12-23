//! Measured acceptance tests for the spatial stochastic solver.
//!
//! Every test states its bound in the name and prints the measured numbers, so
//! `cargo test -p physis-reaction --test spatial -- --nocapture` doubles as the
//! evidence log for the numbers quoted in the module docs.

use std::time::Instant;

use physis_reaction::bridge::{ContinuumBridge, Grid1D, Wall};
use physis_reaction::spatial::{SpatialGrid, SpatialSsa};
use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec, reversible_pair};
use physis_space::Cell;

/// Reaction–diffusion length from a log-linear fit of the mean profile.
fn fitted_length(means: &[f64], from: usize, to: usize) -> f64 {
    let xs: Vec<f64> = (from..=to).map(|x| x as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|x| means[*x as usize].ln()).collect();
    let count = xs.len() as f64;
    let mean_x = xs.iter().sum::<f64>() / count;
    let mean_y = ys.iter().sum::<f64>() / count;
    let mut covariance = 0.0;
    let mut variance = 0.0;
    for (x, y) in xs.iter().zip(&ys) {
        covariance += (x - mean_x) * (y - mean_y);
        variance += (x - mean_x) * (x - mean_x);
    }
    -variance / covariance
}

/// Analytic decay length of the discrete hopping chain with first-order decay,
/// reported next to the continuum value for context.
fn discrete_length(hop_rate: f64, decay: f64) -> f64 {
    let u = decay / (2.0 * hop_rate);
    1.0 / -(1.0 + u - (u * u + 2.0 * u).sqrt()).ln()
}

#[test]
fn well_mixed_limit_stationary_mean_is_within_3_se_of_mean_field() {
    let (k1, k2) = (1.0, 2.0);
    let cells = 4;
    let molecules = 10_u64;
    let total = molecules * cells as u64;
    // Hopping (4·γ per molecule) is four times faster than the reaction
    // relaxation rate k1 + k2, so the strip is spatially uniform.
    let diffusivity = 200.0;
    let net = reversible_pair(k1, k2).unwrap();
    let grid = SpatialGrid::uniform(cells, 1, 1.0, 1.0, diffusivity).unwrap();
    let mut solver = SpatialSsa::new(net, grid, 0xC0FFEE).unwrap();
    let domain: Vec<Cell> = (0..cells).map(|x| Cell::new(x as i64, 0)).collect();
    solver.seed_cells(&domain, &[molecules, 0]).unwrap();

    let window = 40.0;
    let report = solver.run(window, 1.0).unwrap();
    assert!(report.conserved());

    let mean_a: f64 = domain
        .iter()
        .map(|cell| solver.mean_counts(*cell).unwrap()[0])
        .sum();
    let p = k2 / (k1 + k2);
    let analytic_mean = total as f64 * p;
    let analytic_var = total as f64 * p * (1.0 - p);
    let correlation_time = 1.0 / (k1 + k2);
    let standard_error = (2.0 * correlation_time * analytic_var / window).sqrt();
    let deviation = (mean_a - analytic_mean).abs();
    eprintln!(
        "well-mixed: mean(A)={mean_a:.3} analytic={analytic_mean:.3} 3SE={:.3} \
         deviation={deviation:.3} events={} hops={} window={window}",
        3.0 * standard_error,
        report.reaction_events(),
        report.hop_events()
    );
    assert!(
        deviation <= 3.0 * standard_error,
        "mean(A)={mean_a} analytic={analytic_mean} 3SE={} (events={}, hops={})",
        3.0 * standard_error,
        report.reaction_events(),
        report.hop_events()
    );
    assert!(report.hop_events() > report.reaction_events());
    assert!(report.conserved(), "total molecules must stay exact");
}

#[test]
fn diffusion_limit_profile_matches_analytic_length_within_10_percent() {
    let decay = 1.0;
    let diffusivity = 9.0;
    let spacing = 1.0;
    let cells_x = 14;
    let rows = 4;
    let source = 16_u64;

    let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(decay)),
    )
    .unwrap();
    // Only A moves: B is inert and stays where it is made.
    let grid = SpatialGrid::new(
        cells_x,
        rows,
        spacing,
        1.0,
        physis_reaction::spatial::Diffusivity::PerSpecies(vec![diffusivity, 0.0]),
    )
    .unwrap();
    let mut solver = SpatialSsa::new(net, grid, 0x5EED).unwrap();

    // A fixed reservoir plane at x = 0; the far boundary is reflecting.
    let mut sources = Vec::new();
    for y in 0..rows {
        sources.push(Cell::new(0, y as i64));
    }
    solver.seed_cells(&sources, &[source, 0]).unwrap();
    for &cell in &sources {
        solver.pin(cell).unwrap();
    }

    solver.run(100.0, 1.0).unwrap();
    solver.reset_statistics();
    let window = 400.0;
    let relaxed = solver.run(100.0 + window, 1.0).unwrap();
    assert!(relaxed.reaction_events() > 0 && relaxed.hop_events() > 0);

    let mut profile = vec![0.0; cells_x];
    for (x, mean) in profile.iter_mut().enumerate() {
        let mut sum = 0.0;
        for y in 0..rows {
            sum += solver.mean_counts(Cell::new(x as i64, y as i64)).unwrap()[0];
        }
        *mean = sum / rows as f64;
    }
    let fitted = fitted_length(&profile, 1, 6);
    let analytic = (diffusivity / decay).sqrt() * spacing;
    let discrete = discrete_length(diffusivity / (spacing * spacing), decay) * spacing;
    let relative = (fitted - analytic).abs() / analytic;
    eprintln!(
        "diffusion limit: fitted length={fitted:.3} cells, analytic sqrt(D/k)={analytic:.3}, \
         discrete-lattice value={discrete:.3}, relative error={:.2}%",
        100.0 * relative
    );
    eprintln!(
        "profile x=0..8: {:?}",
        profile[..9]
            .iter()
            .map(|m| (m * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    eprintln!(
        "diffusion limit run: hops={} reactions={} active cells={:.1}",
        relaxed.hop_events(),
        relaxed.reaction_events(),
        relaxed.mean_active_cells()
    );
    assert!(
        relative <= 0.10,
        "fitted decay length {fitted} vs analytic {analytic} (relative error {relative})"
    );
}

#[test]
fn hybrid_seam_conserves_molecules_exactly_across_region_switches() {
    let net = reversible_pair(1.0, 1.0).unwrap();
    let grid = SpatialGrid::uniform(8, 3, 1.0, 1.0, 0.25).unwrap();
    let mut solver = SpatialSsa::with_threshold(net, grid, 11, 100).unwrap();
    let mut initial = Vec::new();
    for y in 0..3 {
        for x in 0..8 {
            let counts = if x < 4 { [400_u64, 0] } else { [4_u64, 0] };
            initial.push((Cell::new(x, y), counts));
        }
    }
    for (cell, counts) in &initial {
        solver.seed(*cell, counts).unwrap();
    }
    let expected: u64 = initial
        .iter()
        .map(|(_, counts)| counts.iter().sum::<u64>())
        .sum();

    let report = solver.run(200.0, 0.5).unwrap();
    for step in &report.steps {
        assert_eq!(
            step.total_molecules_before(),
            step.total_molecules_after(),
            "step at t={} changed the total {} -> {}",
            step.start_time,
            step.total_molecules_before(),
            step.total_molecules_after()
        );
        assert_eq!(
            step.total_molecules_after(),
            expected,
            "step at t={} left the initial total",
            step.start_time
        );
    }
    assert!(report.conserved());
    assert_eq!(solver.total_molecules(), expected);
    let seam_steps = report
        .steps
        .iter()
        .filter(|step| step.stochastic_cells > 0 && step.continuum_cells > 0)
        .count();
    eprintln!(
        "hybrid: total={expected} exact over {} steps; region flips={} seam steps={} \
         stochastic events={} hops={} continuum firings={}",
        report.steps.len(),
        report.region_flips(),
        seam_steps,
        report.reaction_events(),
        report.hop_events(),
        report.continuum_firings()
    );
    assert!(seam_steps > 0, "expected steps with both regions present");
    assert!(
        report.region_flips() > 0,
        "expected cells to cross the threshold"
    );
    assert!(report.reaction_events() > 0, "no Gillespie reactions fired");
    assert!(report.continuum_firings() > 0, "no continuum firings");
    assert!(report.hop_events() > 0, "no stochastic hops");
}

#[test]
fn empty_domain_costs_nothing_while_a_full_domain_does_work() {
    let net = reversible_pair(1.0, 0.5).unwrap();
    let grid = SpatialGrid::uniform(32, 32, 1.0, 1.0, 5.0).unwrap();
    let steps = 500;
    let dt = 0.01;

    let mut empty = SpatialSsa::new(net.clone(), grid.clone(), 3).unwrap();
    let started = Instant::now();
    let empty_report = empty.run(steps as f64 * dt, dt).unwrap();
    let empty_time = started.elapsed();
    assert_eq!(empty_report.peak_active_cells(), 0);
    assert_eq!(empty_report.reaction_events(), 0);
    assert_eq!(empty_report.hop_events(), 0);
    assert!(empty_report.mean_active_tiles() == 0.0);
    assert!(empty_report.steps.iter().all(|step| step.active_cells == 0));

    let mut full = SpatialSsa::new(net, grid.clone(), 3).unwrap();
    let cells: Vec<Cell> = (0..grid.cells()).map(|i| grid.cell_of(i)).collect();
    full.seed_cells(&cells, &[8, 2]).unwrap();
    let started = Instant::now();
    let full_report = full.run(steps as f64 * dt, dt).unwrap();
    let full_time = started.elapsed();
    assert!(full_report.reaction_events() > 0);
    assert_eq!(full_report.peak_active_cells(), grid.cells());
    assert!(full_report.conserved());

    eprintln!(
        "cost: {steps} steps over {} cells; empty={empty_time:?} (active cells 0, tiles 0), \
         full={full_time:?} (active cells {}, tiles {:.0}, events {}), ratio {:.1}x",
        grid.cells(),
        full_report.mean_active_cells(),
        full_report.mean_active_tiles(),
        full_report.reaction_events(),
        full_time.as_secs_f64() / empty_time.as_secs_f64().max(1e-9)
    );
    assert!(
        full_time > empty_time * 10,
        "empty domain should be far cheaper than a fully occupied one \
         (empty={empty_time:?}, full={full_time:?})"
    );

    // A handful of occupied cells in a large domain only allocate themselves
    // and their halo, and only their tiles are reported active.
    let mut sparse = SpatialSsa::new(reversible_pair(1.0, 0.5).unwrap(), grid.clone(), 4).unwrap();
    let occupied = [Cell::new(0, 0), Cell::new(31, 31), Cell::new(17, 5)];
    for cell in occupied {
        sparse.seed(cell, &[6, 0]).unwrap();
    }
    let report = sparse.run(0.05, 0.01).unwrap();
    eprintln!(
        "sparse: {} occupied cells of {} -> {} slots, {:.2} active tiles per step",
        occupied.len(),
        grid.cells(),
        sparse.allocated_slots(),
        report.mean_active_tiles()
    );
    assert!(sparse.occupied_cells() >= occupied.len());
    assert!(report.peak_active_cells() <= 4 * occupied.len());
    assert_eq!(report.mean_active_tiles(), 3.0);
    assert!(
        sparse.allocated_slots() * 4 < grid.cells(),
        "the store should stay proportional to occupancy, not to the domain"
    );
}

#[test]
fn all_continuum_run_matches_the_continuum_bridge() {
    let net = reversible_pair(1.0, 0.5).unwrap();
    let cells = 8;
    let spacing = 1.0;
    let diffusivity = 0.1;
    let grid = SpatialGrid::uniform(cells, 1, spacing, 1.0, diffusivity).unwrap();
    let mut solver = SpatialSsa::with_threshold(net.clone(), grid, 7, 100).unwrap();
    let initial: Vec<[u64; 2]> = (0..cells).map(|x| [500 - 50 * x as u64, 0]).collect();
    let mut bridge_initial = Vec::new();
    for (x, counts) in initial.iter().enumerate() {
        solver.seed(Cell::new(x as i64, 0), counts).unwrap();
        bridge_initial.push(vec![counts[0] as f64, counts[1] as f64]);
    }
    let bridge_grid = Grid1D::new(cells, spacing, 1.0, diffusivity).unwrap();
    let mut bridge = ContinuumBridge::new(
        net,
        bridge_grid,
        &bridge_initial,
        Wall::Sealed,
        Wall::Sealed,
    )
    .unwrap();

    let dt = 0.01;
    let t_end = 1.0;
    let report = solver.run(t_end, dt).unwrap();
    bridge.integrate(t_end, dt).unwrap();
    assert!(report.conserved());
    let mut worst: f64 = 0.0;
    for x in 0..cells {
        let spatial = solver.counts(Cell::new(x as i64, 0)).unwrap()[0] as f64;
        let continuum = bridge.concentration(x, 0) * spacing;
        worst = worst.max((spatial - continuum).abs() / continuum);
    }
    eprintln!(
        "continuum seam vs bridge: worst per-cell relative difference={:.3}%          (continuum firings={})",
        100.0 * worst,
        report.continuum_firings()
    );
    assert!(
        worst < 0.03,
        "spatial continuum cells diverge from ContinuumBridge by {:.3}%",
        100.0 * worst
    );
}
