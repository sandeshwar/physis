//! Lid-driven cavity in three dimensions at Re = 400.
//!
//! The same unit cube as the Re = 100 case with `ν = U L / Re = 1/400`. The
//! sharper flow exercises the TVD (`LimitedSecondOrderUpwind`) momentum
//! reconstruction at a higher Reynolds number. The `u` velocity along the
//! vertical centreline `x = y = 0.5` is compared with the two-dimensional
//! cavity at Re = 400 and the same resolution, and both are compared with
//! Table I of
//!
//! > U. Ghia, K. N. Ghia, C. T. Shin, “High-Re solutions for incompressible
//! > flow using the Navier–Stokes equations and a multigrid method”,
//! > J. Comput. Phys. 48 (1982) 387–411.
//!
//! The test reports the mid-plane profile difference, the convergence of the
//! 2D reference toward Ghia, the CG iteration counts and the wall clock.

use std::time::Instant;

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{AdvectionScheme, CflControl, CflControl3D, Grid2D, Grid3D};

const REYNOLDS: f64 = 400.0;
const LID_SPEED: f64 = 1.0;
const VISCOSITY: f64 = LID_SPEED / REYNOLDS;

/// Steady-state criterion: the largest face acceleration `|Δv| / dt` over a
/// step, in m/s², matching the 2D cavity benchmark.
const STEADY_TOLERANCE: f64 = 1.0e-5;
const MAX_STEPS: usize = 200_000;
const MAX_COURANT: f64 = 0.9;

/// Published `u`-velocity along the vertical centreline `x = 0.5` at Re = 400,
/// from Ghia et al. (1982) Table I: `(y, u)`.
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

struct CavityRun {
    n: usize,
    steps: usize,
    mean_iterations: f64,
    max_iterations: usize,
    wall_clock: f64,
    steady_rate: f64,
    profile: Vec<(f64, f64)>,
}

/// Integrates the 3D cube from rest until the velocity field stops changing.
fn run_3d(n: usize) -> CavityRun {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let config = FlowConfig3D::new(VISCOSITY)
        .with_bounds(FlowBounds3D::no_slip())
        .with_lid_velocity([LID_SPEED, 0.0, 0.0])
        .with_advection(AdvectionScheme::LimitedSecondOrderUpwind);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let cfl = CflControl3D::new(MAX_COURANT);
    let (nx, ny, nz) = (grid.nx(), grid.ny(), grid.nz());
    let mut previous = flow.velocity().clone();
    let started = Instant::now();
    let mut steps = 0usize;
    let mut iterations = 0usize;
    let mut max_iterations = 0usize;
    let mut rate;
    loop {
        let step = flow.step(&cfl, 1.0, None, None).unwrap();
        steps += 1;
        iterations += step.pressure_iterations;
        max_iterations = max_iterations.max(step.pressure_iterations);
        let mut change: f64 = 0.0;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..=nx {
                    let now = flow.velocity().x.value(i as isize, j as isize, k as isize);
                    let old = previous.x.value(i as isize, j as isize, k as isize);
                    change = change.max((now - old).abs());
                }
            }
        }
        for k in 0..nz {
            for j in 0..=ny {
                for i in 0..nx {
                    let now = flow.velocity().y.value(i as isize, j as isize, k as isize);
                    let old = previous.y.value(i as isize, j as isize, k as isize);
                    change = change.max((now - old).abs());
                }
            }
        }
        for k in 0..=nz {
            for j in 0..ny {
                for i in 0..nx {
                    let now = flow.velocity().z.value(i as isize, j as isize, k as isize);
                    let old = previous.z.value(i as isize, j as isize, k as isize);
                    change = change.max((now - old).abs());
                }
            }
        }
        rate = change / step.dt;
        previous = flow.velocity().clone();
        if rate < STEADY_TOLERANCE || steps >= MAX_STEPS {
            break;
        }
    }
    let wall_clock = started.elapsed().as_secs_f64();
    assert!(
        rate < STEADY_TOLERANCE,
        "3D cavity Re={REYNOLDS:.0} n={n} did not reach steady state within {MAX_STEPS} steps (rate {rate:e})"
    );
    CavityRun {
        n,
        steps,
        mean_iterations: iterations as f64 / steps as f64,
        max_iterations,
        wall_clock,
        steady_rate: rate,
        profile: centreline_profile(&flow),
    }
}

/// Integrates the 2D square cavity from rest until the velocity field stops
/// changing.
fn run_2d(n: usize) -> CavityRun {
    let grid = Grid2D::square(1.0, n).unwrap();
    let config = FlowConfig::new(VISCOSITY)
        .with_bounds(FlowBounds::no_slip())
        .with_lid_velocity(LID_SPEED);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let cfl = CflControl::new(MAX_COURANT);
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut previous = flow.velocity().clone();
    let started = Instant::now();
    let mut steps = 0usize;
    let mut iterations = 0usize;
    let mut max_iterations = 0usize;
    let mut rate;
    loop {
        let step = flow.step(&cfl, 1.0, None, None).unwrap();
        steps += 1;
        iterations += step.pressure_iterations;
        max_iterations = max_iterations.max(step.pressure_iterations);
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
    let wall_clock = started.elapsed().as_secs_f64();
    assert!(
        rate < STEADY_TOLERANCE,
        "2D cavity Re={REYNOLDS:.0} n={n} did not reach steady state within {MAX_STEPS} steps (rate {rate:e})"
    );
    let profile = centreline_profile_2d(&flow);
    CavityRun {
        n,
        steps,
        mean_iterations: iterations as f64 / steps as f64,
        max_iterations,
        wall_clock,
        steady_rate: rate,
        profile,
    }
}

/// `u` along the vertical centreline `x = y = 0.5` of the cube as `(z, u)`
/// pairs at the cell-centred rows, interpolating the two adjacent `x` faces
/// and `y` rows when the grid has an odd resolution.
fn centreline_profile(flow: &IncompressibleFlow3D) -> Vec<(f64, f64)> {
    let grid = flow.grid();
    let (nx, nz) = (grid.nx(), grid.nz());
    let dz = grid.dz();
    let half = nx / 2;
    let east_weight = if nx.is_multiple_of(2) { 0.0 } else { 0.5 };
    let mut profile = Vec::with_capacity(nz);
    for k in 0..nz {
        let west = u_at_mid_plane(flow, half, k);
        let east = u_at_mid_plane(flow, (half + 1).min(nx), k);
        let u = (1.0 - east_weight) * west + east_weight * east;
        profile.push(((k as f64 + 0.5) * dz, u));
    }
    profile
}

/// `u` averaged across the mid-plane in `y`: the two cells straddling
/// `y = 0.5` when the resolution is even, or the single centre cell otherwise.
fn u_at_mid_plane(flow: &IncompressibleFlow3D, i: usize, k: usize) -> f64 {
    let ny = flow.grid().ny();
    let velocity = flow.velocity();
    if ny.is_multiple_of(2) {
        let j = ny / 2;
        0.5 * (velocity.x.value(i as isize, j as isize - 1, k as isize)
            + velocity.x.value(i as isize, j as isize, k as isize))
    } else {
        velocity.x.value(i as isize, (ny / 2) as isize, k as isize)
    }
}

/// `u` along the vertical centreline `x = 0.5` of the 2D cavity as `(y, u)`
/// pairs at the cell-centred rows.
fn centreline_profile_2d(flow: &IncompressibleFlow) -> Vec<(f64, f64)> {
    let grid = flow.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    let dy = grid.dy();
    let half = nx / 2;
    let east_weight = if nx.is_multiple_of(2) { 0.0 } else { 0.5 };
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

fn max_difference(a: &[(f64, f64)], b: &[(f64, f64)]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|((_, ua), (_, ub))| (ua - ub).abs())
        .fold(0.0, f64::max)
}

fn interpolate(profile: &[(f64, f64)], z: f64) -> f64 {
    if let Some((_, u)) = profile.iter().find(|(z0, _)| (z0 - z).abs() < 1e-12) {
        return *u;
    }
    let upper = profile
        .iter()
        .position(|(z0, _)| *z0 > z)
        .unwrap_or(profile.len() - 1);
    if upper == 0 {
        return profile[0].1;
    }
    let (z0, u0) = profile[upper - 1];
    let (z1, u1) = profile[upper];
    let weight = (z - z0) / (z1 - z0);
    u0 + weight * (u1 - u0)
}

fn ghia_error(profile: &[(f64, f64)]) -> f64 {
    GHIA_RE400_U
        .iter()
        .map(|(z, reference)| (interpolate(profile, *z) - reference).abs())
        .fold(0.0, f64::max)
}

fn report(cube: &CavityRun, cavity_2d: &CavityRun) {
    let difference = max_difference(&cube.profile, &cavity_2d.profile);
    println!(
        "3D cavity Re={REYNOLDS:.0} n={}: {} steps, mean CG {:.1} (max {}), {:.1} s, steady {:.2e}",
        cube.n,
        cube.steps,
        cube.mean_iterations,
        cube.max_iterations,
        cube.wall_clock,
        cube.steady_rate
    );
    println!(
        "2D cavity Re={REYNOLDS:.0} n={}: {} steps, mean CG {:.1} (max {}), {:.1} s, steady {:.2e}",
        cavity_2d.n,
        cavity_2d.steps,
        cavity_2d.mean_iterations,
        cavity_2d.max_iterations,
        cavity_2d.wall_clock,
        cavity_2d.steady_rate
    );
    println!(
        "  mid-plane vs 2D max |Δu| = {difference:.5}; 2D vs Ghia max |Δu| = {:.5}; 3D vs Ghia max |Δu| = {:.5}",
        ghia_error(&cavity_2d.profile),
        ghia_error(&cube.profile)
    );
}

fn benchmark(n: usize) -> (CavityRun, CavityRun) {
    let cube = run_3d(n);
    let cavity_2d = run_2d(n);
    report(&cube, &cavity_2d);
    (cube, cavity_2d)
}

#[test]
fn lid_driven_cavity_re400_matches_2d() {
    let n: usize = std::env::var("CAVITY_N")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(16);
    let (cube, cavity_2d) = benchmark(n);
    let difference = max_difference(&cube.profile, &cavity_2d.profile);
    let ghia_2d = ghia_error(&cavity_2d.profile);
    let ghia_3d = ghia_error(&cube.profile);
    // The 3D mid-plane differs from the strictly two-dimensional solution by
    // more than at Re = 100 (`0.051`): the secondary vortices that form on the
    // `y` walls are stronger at higher Reynolds number. The gap is therefore
    // physical, not numerical, and does not shrink with refinement.
    assert!(
        difference < 0.15,
        "3D mid-plane deviates from the 2D cavity by {difference:.5} > 0.15"
    );
    assert!(
        ghia_2d < 0.15,
        "2D cavity error vs Ghia = {ghia_2d:.5} exceeds 0.15"
    );
    assert!(
        ghia_3d < 0.18,
        "3D cavity error vs Ghia = {ghia_3d:.5} exceeds 0.18"
    );
}
