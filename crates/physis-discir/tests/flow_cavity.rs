//! Lid-driven cavity at Re = 100 against the Ghia, Ghia & Shin (1982) benchmark.
//!
//! A unit square cavity has stationary no-slip walls on three sides and a top
//! lid sliding at `u = 1`. With kinematic viscosity `ν = U L / Re = 0.01` the
//! flow settles into a steady primary vortex. The horizontal velocity along the
//! vertical centreline `x = 0.5` is compared with Table I of
//!
//! > U. Ghia, K. N. Ghia, C. T. Shin, “High-Re solutions for incompressible
//! > flow using the Navier–Stokes equations and a multigrid method”,
//! > J. Comput. Phys. 48 (1982) 387–411.
//!
//! The solver is integrated from rest until the velocity field stops changing,
//! and the reported error is the largest absolute difference over the
//! tabulated heights.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D};

const REYNOLDS: f64 = 100.0;
const LID_SPEED: f64 = 1.0;
const VISCOSITY: f64 = LID_SPEED / REYNOLDS;

/// Convergence criterion: the largest face acceleration `|Δv| / dt` over a
/// step, in m/s². The run stops once this falls below the tolerance.
const STEADY_TOLERANCE: f64 = 1.0e-5;
const MAX_STEPS: usize = 200_000;
const MAX_COURANT: f64 = 0.9;

/// Published `u`-velocity along the vertical centreline `x = 0.5` at Re = 100,
/// from Ghia et al. (1982) Table I: `(y, u)`.
const GHIA_RE100_U: &[(f64, f64)] = &[
    (0.9766, 0.84123),
    (0.9688, 0.78871),
    (0.9609, 0.73722),
    (0.9531, 0.68717),
    (0.8516, 0.23151),
    (0.7344, 0.00332),
    (0.6172, -0.13641),
    (0.5000, -0.20581),
    (0.4531, -0.21090),
    (0.2813, -0.15662),
    (0.1719, -0.10150),
    (0.1016, -0.06434),
    (0.0703, -0.04775),
    (0.0625, -0.04192),
    (0.0547, -0.03717),
];

struct CavityReport {
    n: usize,
    steps: usize,
    max_steady_rate: f64,
    profile: Vec<(f64, f64)>,
    max_error: f64,
    mean_pressure_iterations: f64,
}

/// Integrates the unit cavity from rest to steady state on an `n × n` grid.
fn run(n: usize) -> CavityReport {
    let grid = Grid2D::square(1.0, n).unwrap();
    let config = FlowConfig::new(VISCOSITY)
        .with_bounds(FlowBounds::no_slip())
        .with_lid_velocity(LID_SPEED);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let cfl = CflControl::new(MAX_COURANT);
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut previous = flow.velocity().clone();
    let mut steps = 0;
    let mut rate;
    let mut iterations = 0;
    loop {
        let step = flow.step(&cfl, 1.0, None, None).unwrap();
        steps += 1;
        iterations += step.pressure_iterations;
        let mut change: f64 = 0.0;
        for j in 0..ny {
            for i in 0..=nx {
                let now = flow.velocity().x.value(i as isize, j as isize);
                let old = previous.x.value(i as isize, j as isize);
                change = change.max((now - old).abs());
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let now = flow.velocity().y.value(i as isize, j as isize);
                let old = previous.y.value(i as isize, j as isize);
                change = change.max((now - old).abs());
            }
        }
        rate = change / step.dt;
        previous = flow.velocity().clone();
        if rate < STEADY_TOLERANCE || steps >= MAX_STEPS {
            break;
        }
    }
    assert!(
        rate < STEADY_TOLERANCE,
        "cavity n={n} did not reach steady state within {MAX_STEPS} steps (rate {rate:e})"
    );

    let profile = centreline_profile(&flow);
    let mut max_error: f64 = 0.0;
    for (y, u_ref) in GHIA_RE100_U {
        let u = interpolate(&profile, *y);
        max_error = max_error.max((u - u_ref).abs());
    }
    CavityReport {
        n,
        steps,
        max_steady_rate: rate,
        profile,
        max_error,
        mean_pressure_iterations: iterations as f64 / steps as f64,
    }
}

/// `u` along the vertical centreline as `(y, u)` pairs at the cell-centred
/// rows, with `x = 0.5` resolved by interpolating between the two adjacent
/// `x` faces when the grid has odd resolution.
fn centreline_profile(flow: &IncompressibleFlow) -> Vec<(f64, f64)> {
    let grid = flow.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    let dy = grid.dy();
    let half = nx / 2;
    let east_weight = if nx % 2 == 0 { 0.0 } else { 0.5 };
    let mut profile = Vec::with_capacity(ny);
    for j in 0..ny {
        let west = flow.velocity().x.value(half as isize, j as isize);
        let east = flow
            .velocity()
            .x
            .value((half + 1).min(nx) as isize, j as isize);
        let u = (1.0 - east_weight) * west + east_weight * east;
        profile.push(((j as f64 + 0.5) * dy, u));
    }
    profile
}

/// Linearly interpolates a `(y, u)` profile at `y`.
fn interpolate(profile: &[(f64, f64)], y: f64) -> f64 {
    if let Some((_, u)) = profile.iter().find(|(y0, _)| (y0 - y).abs() < 1e-12) {
        return *u;
    }
    let upper = profile
        .iter()
        .position(|(y0, _)| *y0 > y)
        .unwrap_or(profile.len() - 1);
    if upper == 0 {
        return profile[0].1;
    }
    let (y0, u0) = profile[upper - 1];
    let (y1, u1) = profile[upper];
    let weight = (y - y0) / (y1 - y0);
    u0 + weight * (u1 - u0)
}

fn report(cavity: &CavityReport) {
    println!(
        "cavity Re={REYNOLDS:.0} n={}: {} steps, max |Δv|/dt {:.2e}, mean CG {:.1}",
        cavity.n, cavity.steps, cavity.max_steady_rate, cavity.mean_pressure_iterations
    );
    println!(
        "  {:>7} {:>11} {:>11} {:>11}",
        "y", "u (solver)", "u (Ghia)", "abs diff"
    );
    for (y, u_ref) in GHIA_RE100_U {
        let u = interpolate(&cavity.profile, *y);
        println!("  {y:7.4} {u:11.5} {u_ref:11.5} {:11.5}", (u - u_ref).abs());
    }
    println!("  max absolute error: {:.5}", cavity.max_error);
}

#[test]
fn lid_driven_cavity_re100_matches_ghia() {
    // The second-order upwind advection adds numerical diffusion of order `h`,
    // so the 32² centreline profile sits about 2% below the published peak.
    // Halving the spacing (`64²`) halves that gap to about 1%.
    let cavity = run(32);
    report(&cavity);
    assert!(
        cavity.max_error < 0.03,
        "max |u - u_Ghia| = {:.4} exceeds 0.03",
        cavity.max_error
    );
}

#[test]
fn cavity_error_shrinks_with_resolution() {
    let coarse = run(16);
    let fine = run(32);
    report(&coarse);
    report(&fine);
    assert!(fine.max_error < coarse.max_error);
    assert!(fine.max_error < 0.03);
}
