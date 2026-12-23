//! Permeable-wall acceptance tests for the spatial solver.
//!
//! Blueprint 5.4's `couple CapillaryWall` is a boundary-face channel whose net
//! rate per species is `p·A·(c_outside − c_inside)`. These tests measure the
//! channel in the one place where an exact answer is known — a tissue slab fed
//! through one wall and consuming its substrate — and print every number they
//! assert on, so `cargo test -p physis-reaction --test wall -- --nocapture`
//! doubles as the evidence log.

use physis_reaction::bridge::{ContinuumBridge, Grid1D, Side, Wall};
use physis_reaction::spatial::{Diffusivity, SpatialGrid, SpatialRunReport, SpatialSsa, WallSide};
use physis_reaction::{MassAction, MichaelisMenten, ReactionNetwork, ReactionSpec};
use physis_space::Cell;

/// Cells along the slab, one row.
const CELLS: usize = 8;
/// Cell spacing and cross-section, so a cell volume and a wetted face are both
/// `1`, and molecule counts equal concentrations numerically.
const SPACING: f64 = 1.0;
const SECTION: f64 = 1.0;
const LENGTH: f64 = CELLS as f64 * SPACING;
/// Diffusivity of the substrate, `m²/s`.
const DIFFUSIVITY: f64 = 0.005;
/// Reservoir concentration outside the wall.
const OUTSIDE: f64 = 500.0;
/// First-order rate constant `Vmax / Km` of the Michaelis–Menten tissue, `1/s`.
const RATE: f64 = 1.0e-4;
/// Half-saturation far above the operating concentration, so the
/// Michaelis–Menten law is within 0.5% of its first-order limit `RATE · c`.
const KM: f64 = 5.0e4;
/// `Vmax`, `mol/(m³ s)`, chosen so that `Vmax / Km = RATE`.
const VMAX: f64 = RATE * KM;

/// Seeds.
const SEED: u64 = 0x5A11;

/// The tissue: `O2_tissue → CO2` by Michaelis–Menten on `O2_tissue`.
fn tissue() -> ReactionNetwork {
    let mut net = ReactionNetwork::new(["O2_tissue", "CO2"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("AerobicRespiration", [("O2_tissue", 1.0)], [("CO2", 1.0)])
            .with_law(MichaelisMenten::new(VMAX, KM)),
    )
    .unwrap();
    net
}

/// The same tissue with a first-order mass-action law, whose steady profile is
/// exact and which the deterministic bridge integrates directly.
fn first_order_tissue() -> ReactionNetwork {
    let mut net = ReactionNetwork::new(["O2_tissue", "CO2"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("decay", [("O2_tissue", 1.0)], [("CO2", 1.0)])
            .with_law(MassAction::new(RATE)),
    )
    .unwrap();
    net
}

fn slab_grid() -> SpatialGrid {
    SpatialGrid::new(
        CELLS,
        1,
        SPACING,
        SECTION,
        Diffusivity::PerSpecies(vec![DIFFUSIVITY, DIFFUSIVITY]),
    )
    .unwrap()
}

/// A capillary wall that passes only the substrate, at permeability `p`.
fn capillary(p: f64) -> Wall {
    Wall::Permeable {
        outside: vec![OUTSIDE, 0.0],
        permeability: vec![p, 0.0],
    }
}

/// Continuum decay length `sqrt(k / D)` and the slab's conductance per unit area
/// `D·λ·tanh(λL)`, both in `m/s` for a concentration flux.
fn first_order_constants() -> (f64, f64) {
    let lambda = (RATE / DIFFUSIVITY).sqrt();
    (lambda, DIFFUSIVITY * lambda * (lambda * LENGTH).tanh())
}

/// Flux through a wall of permeability `p` into a slab of conductance `g`:
/// the series resistance `1/p + 1/g`, in molecules/(m² s).
fn series_flux(p: f64, g: f64) -> f64 {
    p * OUTSIDE * g / (p + g)
}

/// Thomas algorithm for a tridiagonal system.
fn solve_tridiagonal(lower: &[f64], diag: &[f64], upper: &[f64], rhs: &[f64]) -> Vec<f64> {
    let n = diag.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    c[0] = upper[0] / diag[0];
    d[0] = rhs[0] / diag[0];
    for i in 1..n {
        let denom = diag[i] - lower[i] * c[i - 1];
        c[i] = if i + 1 < n { upper[i] / denom } else { 0.0 };
        d[i] = (rhs[i] - lower[i] * d[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = d[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = d[i] - c[i] * x[i + 1];
    }
    x
}

/// Exact first-order steady profile on the solver's own lattice.
///
/// Cell `i` balances first-order loss `RATE · cᵢ` against the face flux
/// `D·A·(cᵢ₋₁ − cᵢ)/h`, cell `0` also balances the wall flux `p·A·(c_out − c₀)`
/// and the last cell has no flux through its far face. That is the linear
/// system the stochastic master equation averages to, so it is the analytic
/// reference for the simulated flux.
fn discrete_profile(p: f64) -> Vec<f64> {
    let n = CELLS;
    let kappa = RATE * SPACING * SPACING / DIFFUSIVITY;
    let beta = p * SPACING / DIFFUSIVITY;
    let mut lower = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let mut upper = vec![0.0; n];
    let mut rhs = vec![0.0; n];
    diag[0] = 1.0 + kappa + beta;
    upper[0] = -1.0;
    rhs[0] = beta * OUTSIDE;
    for cell in 1..n - 1 {
        lower[cell] = -1.0;
        diag[cell] = 2.0 + kappa;
        upper[cell] = -1.0;
    }
    lower[n - 1] = -1.0;
    diag[n - 1] = 1.0 + kappa;
    solve_tridiagonal(&lower, &diag, &upper, &rhs)
}

/// Flux through the wall at the discrete steady state, molecules/(m² s).
fn discrete_flux(p: f64) -> f64 {
    p * (OUTSIDE - discrete_profile(p)[0])
}

/// The `p → ∞` limit of the same lattice: wall cell pinned at `c_out`, so the
/// supply is exactly the first-order consumption `RATE · Σ cᵢ`.
fn fixed_concentration_flux() -> f64 {
    let (_, slab) = first_order_constants();
    RATE * discrete_profile(1.0e12 * slab).iter().sum::<f64>()
}

/// Seeds a solver with an analytic first-order profile, rounded to molecules.
fn seed_profile(solver: &mut SpatialSsa, profile: &[f64]) {
    for (cell, &count) in profile.iter().enumerate() {
        solver
            .seed(Cell::new(cell as i64, 0), &[count.round() as u64, 0])
            .unwrap();
    }
}

fn assert_integer_balance(report: &SpatialRunReport) {
    for step in &report.steps {
        assert!(
            step.balance_holds(),
            "step at t={}: before={} inflow={} outflow={} after={}",
            step.start_time,
            step.total_molecules_before(),
            step.wall_inflow_total(),
            step.wall_outflow_total(),
            step.total_molecules_after()
        );
    }
    assert!(
        report.molecule_balance_holds(),
        "run ledger does not close: start={:?} inflow={:?} outflow={:?} end={:?}",
        report.totals_start,
        report.wall_inflow(),
        report.wall_outflow(),
        report.totals_end
    );
}

/// Runs a seeded slab for `window` past a short settle and returns the
/// time-averaged wall flux in molecules/(m² s) and the run report.
fn steady_wall_flux(
    solver: &mut SpatialSsa,
    profile: &[f64],
    settle: f64,
    window: f64,
    dt: f64,
) -> (f64, SpatialRunReport) {
    seed_profile(solver, profile);
    solver.run(settle, dt).unwrap();
    let report = solver.run(settle + window, dt).unwrap();
    assert_integer_balance(&report);
    (report.mean_wall_flux(SECTION)[0], report)
}

/// `sqrt((inflow + outflow) / (inflow − outflow)²)`: the relative statistical
/// noise of a net wall transfer over the window, for context in the prints.
fn relative_noise(report: &SpatialRunReport) -> f64 {
    let inflow: u64 = report.wall_inflow().iter().sum();
    let outflow: u64 = report.wall_outflow().iter().sum();
    let net = (inflow as f64 - outflow as f64).abs();
    if net == 0.0 {
        return f64::INFINITY;
    }
    ((inflow + outflow) as f64).sqrt() / net
}

#[test]
fn wall_transfers_are_whole_molecules_and_balance_exactly_over_1000_steps() {
    // Stochastic cells: every wall crossing is a Gillespie event in either
    // direction, sampled from the two directional channels.
    let net = ReactionNetwork::new(["O2_tissue"]).unwrap();
    let grid = SpatialGrid::uniform(6, 1, 1.0, 1.0, 0.5).unwrap();
    let mut solver = SpatialSsa::new(net, grid, SEED).unwrap();
    solver
        .set_wall(WallSide::Left, Wall::permeable(1, 200.0, 2.0))
        .unwrap();
    solver.seed(Cell::new(2, 0), &[40]).unwrap();
    let before = solver.species_totals();
    // 0.0625 is exact in binary, so 62.5 / 0.0625 is exactly 1000 steps.
    let report = solver.run(62.5, 0.0625).unwrap();
    assert_eq!(report.steps.len(), 1000);
    assert_integer_balance(&report);
    let inflow = report.wall_inflow()[0];
    let outflow = report.wall_outflow()[0];
    let after = report.totals_end[0];
    assert!(inflow > 0 && outflow > 0, "both wall directions must fire");
    assert_eq!(
        i128::from(after),
        i128::from(before[0]) + i128::from(inflow) - i128::from(outflow),
        "species total must equal start + inflow − outflow exactly"
    );
    assert!(!report.conserved(), "an open wall must change the total");
    eprintln!(
        "stochastic wall, 1000 steps: start={} inflow={inflow} outflow={outflow} end={after} \
         net={} ({:.2} molecules/s)",
        before[0],
        after as i64 - before[0] as i64,
        (after as f64 - before[0] as f64) / report.duration()
    );

    // Continuum cells: the same wall, materialised through the carried
    // fractional residual. Integer equality still holds step by step.
    let net = ReactionNetwork::new(["O2_tissue"]).unwrap();
    let grid = SpatialGrid::uniform(6, 1, 1.0, 1.0, 0.5).unwrap();
    let mut solver = SpatialSsa::with_threshold(net, grid, SEED, 8).unwrap();
    solver
        .set_wall(WallSide::Left, Wall::permeable(1, 250.0, 2.0))
        .unwrap();
    solver
        .seed_cells(&(0..6).map(|x| Cell::new(x, 0)).collect::<Vec<_>>(), &[500])
        .unwrap();
    let before = solver.species_totals();
    let report = solver.run(125.0, 0.125).unwrap();
    assert_eq!(report.steps.len(), 1000);
    assert_integer_balance(&report);
    assert!(report.steps.iter().all(|step| step.continuum_cells == 6));
    let inflow = report.wall_inflow()[0];
    let outflow = report.wall_outflow()[0];
    let after = report.totals_end[0];
    assert!(
        outflow > 0,
        "the cell starts above the reservoir and must empty through the wall"
    );
    assert_eq!(
        i128::from(after),
        i128::from(before[0]) + i128::from(inflow) - i128::from(outflow),
        "continuum wall must obey the same integer ledger"
    );
    eprintln!(
        "continuum wall, 1000 steps: start={} inflow={inflow} outflow={outflow} end={after} \
         net={}",
        before[0],
        after as i64 - before[0] as i64
    );
}

#[test]
fn michaelis_menten_slab_reaches_the_analytic_steady_flux() {
    let (lambda, slab) = first_order_constants();
    let p = slab;
    let profile = discrete_profile(p);
    let mut solver = SpatialSsa::new(tissue(), slab_grid(), SEED).unwrap();
    solver.set_wall(WallSide::Left, capillary(p)).unwrap();

    let (flux, report) = steady_wall_flux(&mut solver, &profile, 2_000.0, 80_000.0, 50.0);
    let analytic = discrete_flux(p);
    let continuum = series_flux(p, slab);
    let relative = (flux - analytic).abs() / analytic;
    let noise = relative_noise(&report);

    let mut worst_profile: f64 = 0.0;
    for (cell, expected) in profile.iter().enumerate() {
        let mean = solver.mean_counts(Cell::new(cell as i64, 0)).unwrap()[0];
        worst_profile = worst_profile.max((mean - expected).abs() / expected);
    }

    eprintln!(
        "steady wall (p = slab conductance = {p:.4e} m/s): flux={flux:.4} molecules/(m² s); \
         analytic first order on the lattice={analytic:.4} (continuum {continuum:.4}, \
         lattice vs continuum {:.2}%), relative error={:.2}% (1σ noise {:.2}%); \
         worst steady-profile deviation={:.2}%; MM vs first order at the wall {:.2}%; \
         decay length sqrt(D/k)={lambda:.3} cells over L={LENGTH}",
        100.0 * (analytic - continuum).abs() / continuum,
        100.0 * relative,
        100.0 * noise,
        100.0 * worst_profile,
        100.0 * profile[0] / (KM + profile[0])
    );
    eprintln!(
        "  wall ledger: inflow={:?} outflow={:?} over {:.0}s, {} steps",
        report.wall_inflow(),
        report.wall_outflow(),
        report.duration(),
        report.steps.len()
    );
    assert!(report.mean_active_cells() > 0.0);
    assert!(
        relative < 0.05,
        "steady wall flux {flux} vs analytic {analytic}: {:.2}% error",
        100.0 * relative
    );
    assert!(
        worst_profile < 0.05,
        "steady profile deviates by {:.2}%",
        100.0 * worst_profile
    );
}

#[test]
fn permeability_sweep_is_monotone_and_saturates_at_the_fixed_concentration_limit() {
    let (_, slab) = first_order_constants();
    let fixed_limit = fixed_concentration_flux();
    let factors = [
        1.0 / 16.0,
        1.0 / 8.0,
        1.0 / 4.0,
        1.0 / 2.0,
        1.0,
        2.0,
        10.0,
        100.0,
    ];
    let window = 20_000.0;
    let dt = 5.0;

    let mut fluxes = Vec::new();
    eprintln!(
        "permeability sweep (slab conductance {slab:.4e} m/s, fixed-concentration limit \
         {fixed_limit:.4} molecules/(m² s)):"
    );
    for factor in factors {
        let p = factor * slab;
        let mut solver = SpatialSsa::with_threshold(tissue(), slab_grid(), SEED, 1).unwrap();
        solver.set_wall(WallSide::Left, capillary(p)).unwrap();
        let profile = discrete_profile(p);
        let (flux, report) = steady_wall_flux(&mut solver, &profile, 1_000.0, window, dt);
        let analytic = discrete_flux(p);
        eprintln!(
            "  p = {factor:>6.2} × conductance = {p:.4e} m/s: flux={flux:.4} \
             (analytic lattice {analytic:.4}, error {:.3}%)",
            100.0 * (flux - analytic).abs() / analytic
        );
        assert!(
            report
                .steps
                .iter()
                .all(|step| step.continuum_cells == CELLS)
        );
        fluxes.push(flux);
    }

    for pair in fluxes.windows(2) {
        assert!(
            pair[1] >= pair[0],
            "flux must not decrease with permeability: {fluxes:?}"
        );
    }
    let saturated = *fluxes.last().unwrap();
    let gap = (saturated - fixed_limit).abs() / fixed_limit;
    eprintln!(
        "saturation: p = 100× conductance gives {saturated:.4}, fixed-concentration limit \
         {fixed_limit:.4}, gap {:.2}%",
        100.0 * gap
    );
    assert!(
        gap < 0.05,
        "flux at p = 100× reference ({saturated}) is {:.2}% from the fixed-concentration \
         limit ({fixed_limit})",
        100.0 * gap
    );
    assert!(
        fluxes[0] < 0.1 * fixed_limit && saturated > 0.9 * fixed_limit,
        "the sweep must span from permeability-limited to saturated: {fluxes:?}"
    );

    // The `p → ∞` limit the sweep approaches is the pinned Dirichlet wall: hold
    // cell 0 at `c_out` and count the oxygen the rest of the tissue burns. A
    // pinned cell does not react, so what crosses its inner face is the
    // consumption downstream of it.
    let mut pinned = SpatialSsa::with_threshold(tissue(), slab_grid(), SEED, 1).unwrap();
    let dirichlet = discrete_profile(1.0e12 * slab);
    seed_profile(&mut pinned, &dirichlet);
    pinned.pin(Cell::new(0, 0)).unwrap();
    pinned.run(1_000.0, dt).unwrap();
    let window_report = pinned.run(1_000.0 + window, dt).unwrap();
    let pin_flux = window_report.continuum_firings() as f64 / (window * SECTION);
    let interface = RATE * dirichlet[1..].iter().sum::<f64>();
    let pin_gap = (pin_flux - interface).abs() / interface;
    eprintln!(
        "pinned Dirichlet wall (the p → ∞ limit): {pin_flux:.4} molecules/(m² s) crosses its \
         inner face vs analytic {interface:.4} downstream of the pinned cell, gap {:.2}%",
        100.0 * pin_gap
    );
    assert!(
        pin_gap < 0.01,
        "pinned wall flux {pin_flux} vs analytic {interface}"
    );
}

#[test]
fn stochastic_wall_mean_matches_the_deterministic_bridge_within_5_percent() {
    let (_, slab) = first_order_constants();
    let p = slab;
    let profile = discrete_profile(p);
    let window = 110_000.0;

    let mut solver = SpatialSsa::new(first_order_tissue(), slab_grid(), SEED).unwrap();
    solver.set_wall(WallSide::Left, capillary(p)).unwrap();
    let (stochastic, report) = steady_wall_flux(&mut solver, &profile, 2_000.0, window, 50.0);

    let grid = Grid1D::new(CELLS, SPACING, SECTION, DIFFUSIVITY).unwrap();
    let initial: Vec<Vec<f64>> = profile.iter().map(|c| vec![*c, 0.0]).collect();
    let mut bridge = ContinuumBridge::new(
        first_order_tissue(),
        grid,
        &initial,
        capillary(p),
        Wall::Sealed,
    )
    .unwrap();
    let bridge_dt = 10.0;
    bridge.integrate(2_000.0, bridge_dt).unwrap();
    let steps = (window / bridge_dt).round() as usize;
    let mut integral = 0.0;
    for _ in 0..steps {
        bridge.step(bridge_dt).unwrap();
        integral += bridge.wall_flux(Side::Left, 0) * bridge_dt;
    }
    let deterministic = integral / (steps as f64 * bridge_dt);

    let relative = (stochastic - deterministic).abs() / deterministic;
    let analytic = discrete_flux(p);
    eprintln!(
        "wall agreement: stochastic={stochastic:.4} molecules/(m² s), deterministic \
         ContinuumBridge={deterministic:.4} (analytic lattice {analytic:.4}), \
         difference={:.2}%; stochastic 1σ noise {:.2}%; deterministic error vs analytic {:.2}%",
        100.0 * relative,
        100.0 * relative_noise(&report),
        100.0 * (deterministic - analytic).abs() / analytic
    );
    assert!(
        relative < 0.05,
        "stochastic wall {stochastic} vs deterministic {deterministic}: {:.2}%",
        100.0 * relative
    );
}
