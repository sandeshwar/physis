//! de Vahl Davis differentially heated natural-convection cavity.
//!
//! A unit square cavity has no-slip walls on every side, a hot left wall
//! (`T = 1`), a cold right wall (`T = 0`) and adiabatic top and bottom walls.
//! The only driving force is Boussinesq buoyancy, so the flow settles into a
//! single circulation roll: fluid rises along the hot wall and sinks along the
//! cold one. The classical reference is
//!
//! > G. de Vahl Davis, “Natural convection of air in a square cavity: a
//! > bench mark numerical solution”, Int. J. Numer. Methods Fluids 3 (1983)
//! > 249–264,
//!
//! which reports mean hot-wall Nusselt numbers of `Nu = 1.118` at
//! `Ra = 1e3` and `Nu = 2.243` at `Ra = 1e4` for `Pr = 0.71`.
//!
//! The problem is nondimensionalised with `L = 1`, `ΔT = 1`, thermal
//! diffusivity `α = 1` and kinematic viscosity `ν = Pr α = 0.71`, so the
//! Rayleigh number fixes the gravitational acceleration through
//! `Ra = g β ΔT L³ / (ν α) = g` (with `β = 1`): `g = Ra ν α`. The temperature
//! uses the crate's native Dirichlet thermal boundary condition on the two
//! vertical walls; the flow's `thermal_model` supplies the velocity and
//! coefficient fields, while `Scalar2D::advance` applies the state's own
//! boundary conditions to the domain faces.
//!
//! The Nusselt number is measured directly from the wall heat flux implied by
//! the Dirichlet ghost closure. For a square `n × n` grid the discrete
//! derivative at the hot wall is `2 (T_hot - T_0) / h`, so integration over
//! the wall gives
//!
//! ```text
//! Nu = 2 Σ_j (T_hot - T_{0,j}).
//! ```
//!
//! The same sum on the cold wall checks the discrete energy balance. The
//! explicit diffusion limit keeps the runs short; both cases are marched to
//! steady state and the drift of `Nu` over the final tenth of the run is
//! asserted to be negligible. The second-order limited-upwind advection
//! slightly overpredicts `Nu` on these grids, and the reported error shrinks
//! as the grid is refined.

use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{Bc, Bounds, CflControl, Grid2D, Location, Scalar2D};

const HOT: f64 = 1.0;
const COLD: f64 = 0.0;
/// Prandtl number of the air benchmark.
const PRANDTL: f64 = 0.71;
/// Lattice thermal diffusivity `α` (unit height and temperature jump).
const DIFFUSIVITY: f64 = 1.0;
/// Lattice kinematic viscosity `ν = Pr α`.
const VISCOSITY: f64 = PRANDTL * DIFFUSIVITY;
/// Physical time integrated; both cases reach steady state by `t ≈ 0.3`.
const DURATION: f64 = 0.4;
const MAX_COURANT: f64 = 0.9;
const PRESSURE_TOLERANCE: f64 = 1.0e-8;

const RA_1E3: f64 = 1.0e3;
const RA_1E4: f64 = 1.0e4;
const NU_BENCHMARK_1E3: f64 = 1.118;
const NU_BENCHMARK_1E4: f64 = 2.243;
/// Accepted relative deviation from the benchmark on the reported grids.
const TOLERANCE: f64 = 0.02;

struct CavityReport {
    ra: f64,
    n: usize,
    max_speed: f64,
    nusselt_hot: f64,
    nusselt_cold: f64,
    nusselt_drift: f64,
}

/// Mean Nusselt number on the hot (`hot_wall = true`) or cold wall, from the
/// wall heat flux of the discrete Dirichlet closure.
fn wall_nusselt(temperature: &Scalar2D, hot_wall: bool) -> f64 {
    let grid = temperature.grid();
    let mut sum = 0.0;
    for j in 0..grid.ny() {
        sum += if hot_wall {
            HOT - temperature.value(0, j as isize)
        } else {
            temperature.value((grid.nx() - 1) as isize, j as isize) - COLD
        };
    }
    // The boundary face sits half a cell from the first cell centre with a
    // mirrored ghost, so the wall gradient is `2 ΔT / dx` and integrating
    // across the wall contributes `dy`.
    2.0 * (grid.dy() / grid.dx()) * sum
}

/// Integrates one cavity case from the conductive state to steady state.
fn run_case(ra: f64, n: usize) -> CavityReport {
    let grid = Grid2D::square(1.0, n).unwrap();
    let mut temperature = Scalar2D::cell(grid.clone());
    for (i, j) in grid.iter_cells() {
        let [x, _] = grid.cell_center(i, j);
        temperature.set(i, j, [HOT + (COLD - HOT) * x]);
    }
    temperature.set_bounds(Bounds {
        left: Bc::Dirichlet(HOT),
        right: Bc::Dirichlet(COLD),
        bottom: Bc::Neumann,
        top: Bc::Neumann,
    });

    let diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, DIFFUSIVITY);
    let capacity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    let gravity = ra * VISCOSITY * DIFFUSIVITY;
    let config = FlowConfig::new(VISCOSITY)
        .with_buoyancy(Buoyancy::new([0.0, -gravity], 1.0, 0.5))
        .with_bounds(FlowBounds::no_slip())
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let cfl = CflControl::new(MAX_COURANT);

    let mut nusselt_at_window: Option<f64> = None;
    let window_start = DURATION - 0.1;
    while flow.time() < DURATION - 1.0e-12 {
        let thermal = flow.thermal_model(&capacity, &diffusivity);
        let dt = cfl
            .clamp_dt(flow.clamp_dt(&cfl, 1.0).unwrap(), &thermal)
            .unwrap();
        let flow_step = flow.step(&cfl, dt, Some(&temperature), None).unwrap();
        let model = flow.thermal_model(&capacity, &diffusivity);
        temperature = temperature.advance(&model, flow_step.dt).unwrap().state;
        if nusselt_at_window.is_none() && flow.time() + 1.0e-12 >= window_start {
            nusselt_at_window = Some(wall_nusselt(&temperature, true));
        }
    }

    let nusselt_hot = wall_nusselt(&temperature, true);
    let nusselt_cold = wall_nusselt(&temperature, false);
    let nusselt_drift = (nusselt_hot - nusselt_at_window.unwrap()).abs() / nusselt_hot;
    CavityReport {
        ra,
        n,
        max_speed: flow.velocity().max_speed(),
        nusselt_hot,
        nusselt_cold,
        nusselt_drift,
    }
}

fn relative_error(report: &CavityReport, reference: f64) -> f64 {
    (report.nusselt_hot - reference).abs() / reference
}

fn report(case: &CavityReport) {
    println!(
        "natural convection Ra={:.0} n={}: Nu={:.5} (cold {:.5}), |u|_max={:.3}, steady drift {:.2e}",
        case.ra, case.n, case.nusselt_hot, case.nusselt_cold, case.max_speed, case.nusselt_drift
    );
}

#[test]
fn natural_convection_cavity_ra_1e3_matches_benchmark() {
    let coarse = run_case(RA_1E3, 16);
    let fine = run_case(RA_1E3, 32);
    for case in [&coarse, &fine] {
        report(case);
        println!(
            "  Ra=1e3 n={}: relative error vs {NU_BENCHMARK_1E3:.3} = {:.4}",
            case.n,
            relative_error(case, NU_BENCHMARK_1E3)
        );
    }

    let coarse_error = relative_error(&coarse, NU_BENCHMARK_1E3);
    let fine_error = relative_error(&fine, NU_BENCHMARK_1E3);
    assert!(
        fine_error < coarse_error,
        "refining Ra=1e3 from {0}² to {1}² should reduce the error (coarse {coarse_error:.4}, fine {fine_error:.4})",
        coarse.n,
        fine.n
    );
    assert!(
        fine_error < TOLERANCE,
        "Ra=1e3 Nu={:.4} differs from {NU_BENCHMARK_1E3:.3} by {:.2}%",
        fine.nusselt_hot,
        fine_error * 100.0
    );
    assert!(
        (fine.nusselt_hot - fine.nusselt_cold).abs() < 1.0e-6,
        "hot and cold wall fluxes disagree: {:.6} vs {:.6}",
        fine.nusselt_hot,
        fine.nusselt_cold
    );
    assert!(
        fine.nusselt_drift < 1.0e-3,
        "Ra=1e3 Nu still drifting at {:.2e} over the last 0.1 time units",
        fine.nusselt_drift
    );
}

#[test]
fn natural_convection_cavity_ra_1e4_matches_benchmark() {
    let coarse = run_case(RA_1E4, 24);
    let fine = run_case(RA_1E4, 32);
    for case in [&coarse, &fine] {
        report(case);
        println!(
            "  Ra=1e4 n={}: relative error vs {NU_BENCHMARK_1E4:.3} = {:.4}",
            case.n,
            relative_error(case, NU_BENCHMARK_1E4)
        );
    }

    let coarse_error = relative_error(&coarse, NU_BENCHMARK_1E4);
    let fine_error = relative_error(&fine, NU_BENCHMARK_1E4);
    assert!(
        fine_error < coarse_error,
        "refining Ra=1e4 from {0}² to {1}² should reduce the error (coarse {coarse_error:.4}, fine {fine_error:.4})",
        coarse.n,
        fine.n
    );
    assert!(
        fine_error < TOLERANCE,
        "Ra=1e4 Nu={:.4} differs from {NU_BENCHMARK_1E4:.3} by {:.2}%",
        fine.nusselt_hot,
        fine_error * 100.0
    );
    assert!(
        (fine.nusselt_hot - fine.nusselt_cold).abs() < 1.0e-6,
        "hot and cold wall fluxes disagree: {:.6} vs {:.6}",
        fine.nusselt_hot,
        fine.nusselt_cold
    );
    assert!(
        fine.nusselt_drift < 1.0e-3,
        "Ra=1e4 Nu still drifting at {:.2e} over the last 0.1 time units",
        fine.nusselt_drift
    );
}
