//! Permeable-wall permeability validation for the 3D spatial solver.
//!
//! `tests/wall.rs` validated the 2D wall channel against the exact discrete
//! steady state of a first-order tissue slab. This file repeats the validation
//! for the 3D solver: the same eight-cell slab along `x`, but with a finite
//! `CROSS_Y × CROSS_Z` cross-section, fed through a permeable wall over the
//! whole `x = 0` face. The steady state is uniform across the cross-section, so
//! the per-area flux has the same lattice analytic, while the total wall rate
//! is the analytic flux times the wetted area `CROSS_Y · CROSS_Z · h²`.
//!
//! Every number the test asserts on is printed, so
//! `cargo test -p physis-reaction --test spatial3d_wall_sweep -- --nocapture`
//! doubles as the evidence log.

use physis_reaction::bridge::Wall;
use physis_reaction::spatial3d::{
    Diffusivity, SpatialGrid3, SpatialRunReport, SpatialSsa3, WallSide3,
};
use physis_reaction::{MassAction, MichaelisMenten, ReactionNetwork, ReactionSpec};
use physis_space::Cell3;

/// Cells along the slab; the tissue is fed through the `x = 0` wall.
const CELLS_X: usize = 8;
/// Cross-section, cells across the wall: the wall wets every one of them.
const CROSS_Y: usize = 3;
const CROSS_Z: usize = 2;
/// Unit cells, so a cell volume and a face area are both `1`.
const SPACING: f64 = 1.0;
const LENGTH: f64 = CELLS_X as f64 * SPACING;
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
/// exact on the solver's lattice.
fn first_order_tissue() -> ReactionNetwork {
    let mut net = ReactionNetwork::new(["O2_tissue", "CO2"]).unwrap();
    net.add_reaction(
        ReactionSpec::new("decay", [("O2_tissue", 1.0)], [("CO2", 1.0)])
            .with_law(MassAction::new(RATE)),
    )
    .unwrap();
    net
}

fn slab_grid() -> SpatialGrid3 {
    SpatialGrid3::new(
        CELLS_X,
        CROSS_Y,
        CROSS_Z,
        SPACING,
        Diffusivity::PerSpecies(vec![DIFFUSIVITY, DIFFUSIVITY]),
    )
    .unwrap()
}

fn cell_count() -> usize {
    CELLS_X * CROSS_Y * CROSS_Z
}

/// Wetted face area of the wall: one unit face per cross-section cell.
fn wall_area() -> f64 {
    (CROSS_Y * CROSS_Z) as f64 * SPACING * SPACING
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
/// `D·A·(cᵢ₋₁ − cᵢ)/h`, cell `0` also balances the wall flux `P·A·(c_out − c₀)`,
/// with `P` the permeability from the reservoir to the cell centre, and the last cell has no flux through its far face. That is the linear
/// system the stochastic master equation averages to, so it is the analytic
/// reference for the simulated flux.
fn discrete_profile(to_centre: f64) -> Vec<f64> {
    let n = CELLS_X;
    let kappa = RATE * SPACING * SPACING / DIFFUSIVITY;
    let beta = to_centre * SPACING / DIFFUSIVITY;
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

/// Wall permeability in series with the half cell behind it.
fn to_centre(p: f64) -> f64 {
    1.0 / (1.0 / p + SPACING / (2.0 * DIFFUSIVITY))
}

/// Flux through the wall at the discrete steady state, molecules/(m² s).
fn discrete_flux(p: f64) -> f64 {
    to_centre(p) * (OUTSIDE - discrete_profile(to_centre(p))[0])
}

/// The `p → ∞` limit of the same lattice: the wall face held at `c_out`, so the
/// supply is exactly the first-order consumption `RATE · Σ cᵢ`.
fn fixed_concentration_flux() -> f64 {
    let (_, slab) = first_order_constants();
    RATE * discrete_profile(to_centre(1.0e12 * slab))
        .iter()
        .sum::<f64>()
}

/// Seeds every cell of the 3D slab with the `x`-profile, rounded to molecules.
fn seed_profile(solver: &mut SpatialSsa3, profile: &[f64]) {
    for z in 0..CROSS_Z as i64 {
        for y in 0..CROSS_Y as i64 {
            for (x, &concentration) in profile.iter().enumerate() {
                solver
                    .seed(
                        Cell3::new(x as i64, y, z),
                        &[concentration.round() as u64, 0],
                    )
                    .unwrap();
            }
        }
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

/// Runs a seeded 3D slab for `window` past a short settle and returns the
/// time-averaged wall flux per unit wall area, in molecules/(m² s), and the
/// run report.
fn steady_wall_flux(
    solver: &mut SpatialSsa3,
    profile: &[f64],
    settle: f64,
    window: f64,
    dt: f64,
) -> (f64, SpatialRunReport) {
    seed_profile(solver, profile);
    solver.run(settle, dt).unwrap();
    let report = solver.run(settle + window, dt).unwrap();
    assert_integer_balance(&report);
    (report.mean_wall_flux(wall_area())[0], report)
}

#[test]
fn permeability_sweep_is_monotone_and_saturates_at_the_fixed_concentration_limit() {
    let (lambda, slab) = first_order_constants();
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
        "3D permeability sweep: {CELLS_X}×{CROSS_Y}×{CROSS_Z} = {} cells, wetted wall area \
         {:.1} m², slab conductance {slab:.4e} m/s, fixed-concentration limit \
         {fixed_limit:.4} molecules/(m² s):",
        cell_count(),
        wall_area()
    );
    eprintln!(
        "  {:>7}  {:>12}  {:>14}  {:>14}  {:>9}  {:>10}  {:>10}",
        "p/slab", "p (m/s)", "flux", "analytic", "error", "inflow", "outflow"
    );
    for factor in factors {
        let p = factor * slab;
        let mut solver = SpatialSsa3::with_threshold(tissue(), slab_grid(), SEED, 1).unwrap();
        solver.set_wall(WallSide3::Left, capillary(p)).unwrap();
        let profile = discrete_profile(to_centre(p));
        let (flux, report) = steady_wall_flux(&mut solver, &profile, 1_000.0, window, dt);
        let analytic = discrete_flux(p);
        eprintln!(
            "  {factor:>7.2}  {p:>12.4e}  {flux:>14.4}  {analytic:>14.4}  {:>8.2}%  \
             {:>10}  {:>10}",
            100.0 * (flux - analytic).abs() / analytic,
            report.wall_inflow()[0],
            report.wall_outflow()[0],
        );
        assert!(
            report
                .steps
                .iter()
                .all(|step| step.continuum_cells == cell_count()),
            "every slab cell must stay in the continuum regime"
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
    let analytic_saturated = discrete_flux(100.0 * slab);
    let continuum_saturated = series_flux(100.0 * slab, slab);
    eprintln!(
        "3D saturation: p = 100× conductance gives {saturated:.4} molecules/(m² s) \
         (total {:.4} molecules/s over the wetted {:.1} m²) vs fixed-concentration limit \
         {fixed_limit:.4}, gap {:.2}%; discrete analytic at p = 100× is \
         {analytic_saturated:.4} (error {:.2}%), continuum series is {continuum_saturated:.4}; \
         decay length sqrt(D/k)={lambda:.3} cells over L={LENGTH}",
        saturated * wall_area(),
        wall_area(),
        100.0 * gap,
        100.0 * (saturated - analytic_saturated).abs() / analytic_saturated,
    );
    assert!(
        gap < 0.05,
        "flux at p = 100× reference ({saturated}) is {:.2}% from the fixed-concentration \
         limit ({fixed_limit})",
        100.0 * gap
    );
    assert!(
        (saturated - analytic_saturated).abs() / analytic_saturated < 0.05,
        "saturated 3D flux {saturated} vs discrete analytic {analytic_saturated}"
    );
    assert!(
        fluxes[0] < 0.1 * fixed_limit && saturated > 0.9 * fixed_limit,
        "the sweep must span from permeability-limited to saturated: {fluxes:?}"
    );

    // A pinned plane holds the cell centres rather than the face at a
    // concentration: hold every cell of the `x = 0` plane at `c_out` and count the oxygen the
    // rest of the tissue burns. A pinned cell does not react, so what crosses
    // its inner face is the consumption downstream of it.
    let mut pinned = SpatialSsa3::with_threshold(tissue(), slab_grid(), SEED, 1).unwrap();
    let dirichlet = discrete_profile(1.0e12 * slab);
    seed_profile(&mut pinned, &dirichlet);
    for z in 0..CROSS_Z as i64 {
        for y in 0..CROSS_Y as i64 {
            pinned.pin(Cell3::new(0, y, z)).unwrap();
        }
    }
    pinned.run(1_000.0, dt).unwrap();
    let window_report = pinned.run(1_000.0 + window, dt).unwrap();
    // A pinned plane is a Dirichlet reservoir, not a wall channel, so its
    // exchange is not part of the wall ledger; only the flux is measured.
    let pin_flux = window_report.continuum_firings() as f64 / (window * wall_area());
    let interface = RATE * dirichlet[1..].iter().sum::<f64>();
    let pin_gap = (pin_flux - interface).abs() / interface;
    eprintln!(
        "3D pinned Dirichlet plane: {pin_flux:.4} molecules/(m² s) \
         crosses the inner face vs analytic {interface:.4} downstream of the pinned plane, \
         gap {:.2}%",
        100.0 * pin_gap
    );
    assert!(
        pin_gap < 0.01,
        "3D pinned wall flux {pin_flux} vs analytic {interface}"
    );
}

#[test]
fn first_order_slab_matches_the_discrete_lattice_analytic_in_3d() {
    let (_, slab) = first_order_constants();
    let p = slab;
    let profile = discrete_profile(to_centre(p));
    let mut solver =
        SpatialSsa3::with_threshold(first_order_tissue(), slab_grid(), SEED, 1).unwrap();
    solver.set_wall(WallSide3::Left, capillary(p)).unwrap();
    let (flux, report) = steady_wall_flux(&mut solver, &profile, 1_000.0, 40_000.0, 5.0);
    let analytic = discrete_flux(p);
    let relative = (flux - analytic).abs() / analytic;
    eprintln!(
        "3D first-order slab at p = slab conductance = {p:.4e} m/s: flux={flux:.4} \
         molecules/(m² s), analytic discrete={analytic:.4}, error={:.3}%, \
         ledger inflow={} outflow={} over {:.0}s ({} steps)",
        100.0 * relative,
        report.wall_inflow()[0],
        report.wall_outflow()[0],
        report.duration(),
        report.steps.len()
    );
    assert!(
        relative < 0.01,
        "3D first-order wall flux {flux} vs analytic {analytic}: {:.3}% error",
        100.0 * relative
    );
    // The wall in series with the slab, with no lattice in it at all.
    let continuum = series_flux(p, slab);
    assert!(
        (flux - continuum).abs() < 0.01 * continuum,
        "3D first-order wall flux {flux} vs continuum {continuum}"
    );
}
