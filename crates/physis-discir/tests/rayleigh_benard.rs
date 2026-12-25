//! Rayleigh–Bénard convection: onset at the critical Rayleigh number.
//!
//! A horizontal fluid layer of height `H = 1` is held between rigid, isothermal
//! plates and heated from below, with periodic lateral boundaries. The layer is
//! nondimensionalised with `κ = 1`, `ν = 1` and `β ΔT = 1`, so the Rayleigh
//! number is the gravitational acceleration and the Prandtl number is one.
//!
//! A single-roll temperature perturbation is superposed on the quiescent
//! conduction profile. Below the critical value the perturbation decays; above
//! it grows. For rigid boundaries and periodic sides linear stability gives
//! `Ra_c = 1707.762` (Chandrasekhar, *Hydrodynamic and Hydromagnetic
//! Stability*, 1961). The test measures the exponential growth rate at
//! `Ra = 1600` and `Ra = 1800` and interpolates the zero crossing, which must
//! recover `Ra_c` to within a few percent of the continuum value.

use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{Bc, Bounds, CflControl, Grid2D, Location, Scalar2D};

const ASPECT: f64 = 2.0;
const HOT: f64 = 1.0;
const COLD: f64 = 0.0;
const PERTURBATION: f64 = 1.0e-4;
const CRITICAL_RAYLEIGH: f64 = 1707.762;
const DURATION: f64 = 4.0;
const SAMPLE_INTERVAL: f64 = 1.0;
const GROWTH_WINDOW: (f64, f64) = (1.0, 3.0);
const TOLERANCE: f64 = 0.05;

struct CaseReport {
    ra: f64,
    steps: usize,
    mean_cg: f64,
    growth: f64,
    history: Vec<(f64, f64)>,
}

/// Integrates one case from the perturbed conduction state and returns the
/// growth rate of the peak speed over the linear window.
fn run_case(ra: f64, nx: usize, ny: usize) -> CaseReport {
    let grid = Grid2D::new(0.0, 0.0, ASPECT, 1.0, nx, ny).unwrap();
    let mut temperature = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let [x, y] = grid.cell_center(i, j);
        let conductive = COLD + (HOT - COLD) * (1.0 - y);
        let seed = PERTURBATION
            * (2.0 * std::f64::consts::PI * x / ASPECT).cos()
            * (std::f64::consts::PI * y).sin();
        temperature.set_value(i, j, conductive + seed);
    }
    temperature.set_bounds(Bounds {
        left: Bc::Periodic,
        right: Bc::Periodic,
        bottom: Bc::Dirichlet(HOT),
        top: Bc::Dirichlet(COLD),
    });

    let diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    let capacity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    let config = FlowConfig::new(1.0)
        .with_buoyancy(Buoyancy::new([0.0, -ra], 1.0, COLD))
        .with_bounds(FlowBounds::channel())
        .with_pressure_tolerance(1.0e-9);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let cfl = CflControl::new(0.8);

    let mut steps = 0usize;
    let mut total_iterations = 0usize;
    let mut history = Vec::new();
    let mut next_sample = 0.0;
    while flow.time() < DURATION - 1.0e-12 {
        let fstep = flow.step(&cfl, 1.0, Some(&temperature), None).unwrap();
        total_iterations += fstep.pressure_iterations;
        steps += 1;
        let model = flow.thermal_model(&capacity, &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        temperature = tstep.state;
        if flow.time() + 1.0e-12 >= next_sample {
            history.push((flow.time(), flow.velocity().max_speed()));
            next_sample += SAMPLE_INTERVAL;
        }
    }

    let sample_at = |target: f64| {
        history
            .iter()
            .find(|(time, _)| *time >= target - 1.0e-9)
            .copied()
            .unwrap()
    };
    let (t0, v0) = sample_at(GROWTH_WINDOW.0);
    let (t1, v1) = sample_at(GROWTH_WINDOW.1);
    let growth = (v1 / v0).ln() / (t1 - t0);

    CaseReport {
        ra,
        steps,
        mean_cg: total_iterations as f64 / steps as f64,
        growth,
        history,
    }
}

#[test]
fn onset_brackets_the_critical_rayleigh_number() {
    let nx = 32;
    let ny = 16;
    let below = run_case(1600.0, nx, ny);
    let above = run_case(1800.0, nx, ny);

    for case in [&below, &above] {
        println!(
            "Ra={}: {} steps, mean CG {:.1}, growth rate {:+.3}",
            case.ra, case.steps, case.mean_cg, case.growth
        );
        let trace: Vec<String> = case
            .history
            .iter()
            .map(|(t, speed)| format!("t={t:.1}:{speed:.2e}"))
            .collect();
        println!("  {}", trace.join(" "));
    }

    let critical =
        below.ra + (above.ra - below.ra) * (-below.growth) / (above.growth - below.growth);
    let relative_error = (critical - CRITICAL_RAYLEIGH).abs() / CRITICAL_RAYLEIGH;
    println!(
        "interpolated critical Rayleigh number {critical:.1} vs continuum {CRITICAL_RAYLEIGH:.3} (relative error {relative_error:.3})"
    );

    assert!(
        below.growth < 0.0,
        "Ra={} should be below critical but has growth rate {:+.3}",
        below.ra,
        below.growth
    );
    assert!(
        above.growth > 0.0,
        "Ra={} should be above critical but has growth rate {:+.3}",
        above.ra,
        above.growth
    );
    assert!(
        relative_error < TOLERANCE,
        "interpolated critical Rayleigh number {critical:.1} differs from {CRITICAL_RAYLEIGH:.3} by {relative_error:.3}"
    );
}
