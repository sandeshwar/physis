//! Lid-driven cavity at Re = 400 and Re = 1000 against the Ghia, Ghia & Shin
//! (1982) benchmark.
//!
//! The same unit cavity and tabulated heights as the Re = 100 test, with
//! `ν = U L / Re`. The flow is sharper as `Re` rises, so the second-order
//! upwind numerical diffusion costs more at a fixed resolution: at `32²` the
//! centreline error is about `0.004` at Re = 100, `0.056` at Re = 400 and
//! `0.106` at Re = 1000. `32²` is the coarsest grid whose error has settled
//! well below the `16²` values (`0.134` and `0.188`).

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D};

const LID_SPEED: f64 = 1.0;
const STEADY_TOLERANCE: f64 = 1.0e-5;
const MAX_STEPS: usize = 200_000;
const MAX_COURANT: f64 = 0.9;

const GHIA_RE400_U: &[(f64, f64)] = &[
    (0.9766, 0.75837),
    (0.9688, 0.68439),
    (0.9609, 0.61756),
    (0.9531, 0.55892),
    (0.8516, 0.29093),
    (0.7344, 0.16256),
    (0.6172, 0.02135),
    (0.5000, -0.11477),
    (0.4531, -0.17119),
    (0.2813, -0.32726),
    (0.1719, -0.24299),
    (0.1016, -0.14612),
    (0.0703, -0.10338),
    (0.0625, -0.09266),
    (0.0547, -0.08186),
];

const GHIA_RE1000_U: &[(f64, f64)] = &[
    (0.9766, 0.65928),
    (0.9688, 0.57492),
    (0.9609, 0.51117),
    (0.9531, 0.46604),
    (0.8516, 0.33304),
    (0.7344, 0.18719),
    (0.6172, 0.05702),
    (0.5000, -0.06080),
    (0.4531, -0.10648),
    (0.2813, -0.27805),
    (0.1719, -0.38289),
    (0.1016, -0.29730),
    (0.0703, -0.22220),
    (0.0625, -0.20196),
    (0.0547, -0.18109),
];

struct CavityReport {
    n: usize,
    steps: usize,
    max_steady_rate: f64,
    profile: Vec<(f64, f64)>,
    max_error: f64,
}

fn run(n: usize, reynolds: f64, ghia: &[(f64, f64)]) -> CavityReport {
    let viscosity = LID_SPEED / reynolds;
    let grid = Grid2D::square(1.0, n).unwrap();
    let config = FlowConfig::new(viscosity)
        .with_bounds(FlowBounds::no_slip())
        .with_lid_velocity(LID_SPEED);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let cfl = CflControl::new(MAX_COURANT);
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut previous = flow.velocity().clone();
    let mut steps = 0;
    let mut rate;
    loop {
        let step = flow.step(&cfl, 1.0, None, None).unwrap();
        steps += 1;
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
        "cavity Re={reynolds:.0} n={n} did not reach steady state within {MAX_STEPS} steps (rate {rate:e})"
    );

    let profile = centreline_profile(&flow);
    let mut max_error: f64 = 0.0;
    for (y, u_ref) in ghia {
        let u = interpolate(&profile, *y);
        max_error = max_error.max((u - u_ref).abs());
    }
    CavityReport {
        n,
        steps,
        max_steady_rate: rate,
        profile,
        max_error,
    }
}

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

fn report(cavity: &CavityReport, reynolds: f64, ghia: &[(f64, f64)]) {
    println!(
        "cavity Re={reynolds:.0} n={}: {} steps, max |Δv|/dt {:.2e}",
        cavity.n, cavity.steps, cavity.max_steady_rate
    );
    println!(
        "  {:>7} {:>11} {:>11} {:>11}",
        "y", "u (solver)", "u (Ghia)", "abs diff"
    );
    for (y, u_ref) in ghia {
        let u = interpolate(&cavity.profile, *y);
        println!("  {y:7.4} {u:11.5} {u_ref:11.5} {:11.5}", (u - u_ref).abs());
    }
    println!("  max absolute error: {:.5}", cavity.max_error);
}

#[test]
fn lid_driven_cavity_re400_matches_ghia() {
    let cavity = run(32, 400.0, GHIA_RE400_U);
    report(&cavity, 400.0, GHIA_RE400_U);
    assert!(
        cavity.max_error < 0.06,
        "Re=400 max |u - u_Ghia| = {:.4} exceeds 0.06",
        cavity.max_error
    );
}

#[test]
fn lid_driven_cavity_re1000_matches_ghia() {
    let cavity = run(32, 1000.0, GHIA_RE1000_U);
    report(&cavity, 1000.0, GHIA_RE1000_U);
    assert!(
        cavity.max_error < 0.12,
        "Re=1000 max |u - u_Ghia| = {:.4} exceeds 0.12",
        cavity.max_error
    );
}
