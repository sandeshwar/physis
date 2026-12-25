//! Rayleigh–Bénard convection in three dimensions: onset at the critical
//! Rayleigh number.
//!
//! A horizontal fluid layer of height `H = 1` is held between rigid, isothermal
//! plates and heated from below, with periodic lateral boundaries in `x` and
//! `z`. The layer is nondimensionalised with `κ = 1`, `ν = 1` and `β ΔT = 1`,
//! so the Rayleigh number is the gravitational acceleration and the Prandtl
//! number is one.
//!
//! The critical mode of a horizontal layer is a two-dimensional roll, so the
//! three-dimensional cell is seeded with a `z`-invariant temperature
//! perturbation and periodic span. Below the critical value the perturbation
//! decays; above it grows. For rigid boundaries and periodic sides linear
//! stability gives `Ra_c = 1707.762` (Chandrasekhar, *Hydrodynamic and
//! Hydromagnetic Stability*, 1961). The test measures the exponential growth
//! rate at `Ra = 1500` and `Ra = 1800` and interpolates the zero crossing,
//! which must recover `Ra_c` to within a few percent of the continuum value.
//!
//! The cell is a coarse slab over `2 x 1 x 1` (aspect ratio two in `x`): 16
//! cells per unit height in `y` set the discrete onset, while the critical
//! roll is `z`-invariant so four cells of span suffice. The cubic diffusion
//! limit on that `y` spacing is what sets the step count.

use physis_discir::flow3d::{Buoyancy3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{Bc, Bounds3D, CflControl3D, Grid3D, Location3D, Scalar3D};

const ASPECT: f64 = 2.0;
const DEPTH: f64 = 1.0;
const HOT: f64 = 1.0;
const COLD: f64 = 0.0;
const PERTURBATION: f64 = 1.0e-4;
const CRITICAL_RAYLEIGH: f64 = 1707.762;
const DURATION: f64 = 2.5;
const SAMPLE_INTERVAL: f64 = 0.5;
const GROWTH_WINDOW: (f64, f64) = (1.0, 2.5);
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
fn run_case(ra: f64, nx: usize, ny: usize, nz: usize) -> CaseReport {
    let grid = Grid3D::new(0.0, 0.0, 0.0, ASPECT, 1.0, DEPTH, nx, ny, nz).unwrap();
    let mut temperature = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let [x, y, _] = grid.cell_center(i, j, k);
        let conductive = COLD + (HOT - COLD) * (1.0 - y);
        let seed = PERTURBATION
            * (2.0 * std::f64::consts::PI * x / ASPECT).cos()
            * (std::f64::consts::PI * y).sin();
        temperature.set_value(i, j, k, conductive + seed);
    }
    temperature.set_bounds(Bounds3D {
        left: Bc::Periodic,
        right: Bc::Periodic,
        bottom: Bc::Dirichlet(HOT),
        top: Bc::Dirichlet(COLD),
        back: Bc::Periodic,
        front: Bc::Periodic,
    });

    let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    let capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    let config = FlowConfig3D::new(1.0)
        .with_buoyancy(Buoyancy3D::new([0.0, -ra, 0.0], 1.0, COLD))
        .with_bounds(FlowBounds3D::channel())
        .with_pressure_tolerance(1.0e-9);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let cfl = CflControl3D::new(0.8);

    let mut steps = 0usize;
    let mut total_iterations = 0usize;
    let mut history = Vec::new();
    let mut next_sample = 0.0;
    while flow.time() < DURATION - 1.0e-9 {
        let fstep = flow.step(&cfl, 1.0, Some(&temperature), None).unwrap();
        total_iterations += fstep.pressure_iterations;
        steps += 1;
        let model = flow.thermal_model(&capacity, &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        temperature = tstep.state;
        if flow.time() + 1.0e-9 >= next_sample {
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
fn onset_brackets_the_critical_rayleigh_number_in_3d() {
    let nx = 16;
    let ny = 16;
    let nz = 4;
    let start = std::time::Instant::now();
    let below = run_case(1500.0, nx, ny, nz);
    let above = run_case(1800.0, nx, ny, nz);
    let wall = start.elapsed();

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
        "3D grid {nx}x{ny}x{nz} over {ASPECT}x1x{DEPTH} (cells {:.3}x{:.3}x{:.3}), {:.1}s wall: interpolated critical Rayleigh number {critical:.1} vs continuum {CRITICAL_RAYLEIGH:.3} (relative error {relative_error:.3})",
        ASPECT / nx as f64,
        1.0 / ny as f64,
        DEPTH / nz as f64,
        wall.as_secs_f64()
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
