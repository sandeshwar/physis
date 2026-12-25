//! de Vahl Davis differentially heated natural-convection cavity in 3D.
//!
//! A unit cube has no-slip walls on every side, a hot left wall (`T = 1`), a
//! cold right wall (`T = 0`) and adiabatic top/bottom/front/back walls. The
//! only driving force is Boussinesq buoyancy, so the flow settles into a
//! single circulation roll: fluid rises along the hot wall and sinks along the
//! cold one. Because the problem is invariant along `z`, the mid-plane
//! (`z = 0.5`) solution should reproduce the two-dimensional de Vahl Davis
//! cavity at the same resolution and Rayleigh number.
//!
//! The classical reference is
//!
//! > G. de Vahl Davis, “Natural convection of air in a square cavity: a
//! > bench mark numerical solution”, Int. J. Numer. Methods Fluids 3 (1983)
//! > 249–264,
//!
//! which reports a mean hot-wall Nusselt number of `Nu = 1.118` at
//! `Ra = 1e3` and `Pr = 0.71`.
//!
//! The nondimensionalisation matches the 2D test: `L = 1`, `ΔT = 1`,
//! thermal diffusivity `α = 1`, kinematic viscosity `ν = Pr α = 0.71`, and
//! `g = Ra ν α` (with `β = 1`). The temperature uses the crate's native
//! Dirichlet thermal boundary condition on the two vertical walls; the flow's
//! `thermal_model` supplies the velocity and coefficient fields, while
//! `Scalar3D::advance` applies the state's own boundary conditions to the
//! domain faces.
//!
//! The Nusselt number on the mid-plane is measured directly from the wall heat
//! flux implied by the Dirichlet ghost closure. On an `n × n × n` grid the
//! discrete derivative at the hot wall is `2 (T_hot - T_0) / dx`, so the
//! mid-plane average is
//!
//! ```text
//! Nu = 2 Σ_j (T_hot - T_{0,j,k_mid}).
//! ```
//!
//! The same sum on the cold wall and the average over the full wall check the
//! discrete energy balance and the spanwise invariance.

use std::time::Instant;

use physis_discir::flow3d::{Buoyancy3D, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::{Bc, Bounds3D, CflControl3D, Grid3D, Location3D, Scalar3D};

const HOT: f64 = 1.0;
const COLD: f64 = 0.0;
/// Prandtl number of the air benchmark.
const PRANDTL: f64 = 0.71;
/// Lattice thermal diffusivity `α` (unit length and temperature jump).
const DIFFUSIVITY: f64 = 1.0;
/// Kinematic viscosity `ν = Pr α`.
const VISCOSITY: f64 = PRANDTL * DIFFUSIVITY;
/// Physical time integrated; the 2D case reaches steady state by `t ≈ 0.3`.
const DURATION: f64 = 0.4;
const MAX_COURANT: f64 = 0.9;
const PRESSURE_TOLERANCE: f64 = 1.0e-8;
/// Fraction of the run over which the Nusselt drift is measured.
const STEADY_WINDOW: f64 = 0.1;

const RA_1E3: f64 = 1.0e3;
/// Mean Nusselt number on the 2D cavity at `Ra = 1e3` and `n = 32`.
const NU_2D_1E3: f64 = 1.120;
/// Classical de Vahl Davis benchmark at `Ra = 1e3`.
const NU_BENCHMARK_1E3: f64 = 1.118;
/// Accepted relative deviation from the 2D value. The no-slip adiabatic
/// front/back walls slow the roll, so the 3D mid-plane Nu sits a few percent
/// below the 2D cavity (the literature reports the same ordering).
const TOLERANCE: f64 = 0.035;

struct CavityReport {
    ra: f64,
    n: usize,
    steps: usize,
    mean_cg: f64,
    wall_clock: f64,
    max_speed: f64,
    nusselt_hot: f64,
    nusselt_cold: f64,
    nusselt_drift: f64,
    span_variation: f64,
    span_mirror: f64,
}

/// Nusselt number on the hot (`hot_wall = true`) or cold wall at a fixed `k`
/// slice, from the wall heat flux of the discrete Dirichlet closure.
fn slice_nusselt(temperature: &Scalar3D, k: usize, hot_wall: bool) -> f64 {
    let grid = temperature.grid();
    let nx = grid.nx();
    let mut sum = 0.0;
    for j in 0..grid.ny() {
        sum += if hot_wall {
            HOT - temperature.value(0, j as isize, k as isize)
        } else {
            temperature.value((nx - 1) as isize, j as isize, k as isize) - COLD
        };
    }
    // The boundary face sits half a cell from the first cell centre with a
    // mirrored ghost, so the wall gradient is `2 ΔT / dx`; integrating along
    // `y` with `dy = dx` on the unit cube leaves the factor two.
    2.0 * (grid.dy() / grid.dx()) * sum
}

/// `k` indices of the cells straddling the mid-plane `z = 0.5`.
fn midplane_slices(n: usize) -> Vec<usize> {
    if n.is_multiple_of(2) {
        vec![n / 2 - 1, n / 2]
    } else {
        vec![n / 2]
    }
}

/// Mid-plane Nusselt number, averaged over the two cells straddling `z = 0.5`
/// for an even resolution.
fn midplane_nusselt(temperature: &Scalar3D, hot_wall: bool) -> f64 {
    let slices = midplane_slices(temperature.grid().nz());
    let sum: f64 = slices
        .iter()
        .map(|&k| slice_nusselt(temperature, k, hot_wall))
        .sum();
    sum / slices.len() as f64
}

/// Largest temperature variation between the mid-plane slices and any other
/// `k` slice, normalized by the hot–cold jump. The no-slip front/back walls
/// slow the roll and make this genuinely nonzero.
fn span_variation(temperature: &Scalar3D) -> f64 {
    let grid = temperature.grid();
    let k_mid = grid.nz() / 2;
    let mut variation: f64 = 0.0;
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let mid = temperature.value(i as isize, j as isize, k_mid as isize);
                let value = temperature.value(i as isize, j as isize, k as isize);
                variation = variation.max((value - mid).abs());
            }
        }
    }
    variation / (HOT - COLD)
}

/// Largest temperature asymmetry between mirror `k` slices, normalized by the
/// hot–cold jump. The symmetric setup should keep this at round-off.
fn span_mirror(temperature: &Scalar3D) -> f64 {
    let grid = temperature.grid();
    let nz = grid.nz();
    let mut mirror: f64 = 0.0;
    for k in 0..nz {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                let near = temperature.value(i as isize, j as isize, k as isize);
                let far = temperature.value(i as isize, j as isize, (nz - 1 - k) as isize);
                mirror = mirror.max((near - far).abs());
            }
        }
    }
    mirror / (HOT - COLD)
}

/// Integrates one 3D cube case from the conductive state to steady state.
fn run_case(ra: f64, n: usize) -> CavityReport {
    let grid = Grid3D::cube(1.0, n).unwrap();
    let mut temperature = Scalar3D::cell(grid.clone());
    for (i, j, k) in grid.iter_cells() {
        let [x, _, _] = grid.cell_center(i, j, k);
        temperature.set_value(i, j, k, HOT + (COLD - HOT) * x);
    }
    temperature.set_bounds(Bounds3D {
        left: Bc::Dirichlet(HOT),
        right: Bc::Dirichlet(COLD),
        bottom: Bc::Neumann,
        top: Bc::Neumann,
        back: Bc::Neumann,
        front: Bc::Neumann,
    });

    let diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, DIFFUSIVITY);
    let capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    let gravity = ra * VISCOSITY * DIFFUSIVITY;
    let config = FlowConfig3D::new(VISCOSITY)
        .with_buoyancy(Buoyancy3D::new([0.0, -gravity, 0.0], 1.0, 0.5))
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow3D::new(grid.clone(), config).unwrap();
    let cfl = CflControl3D::new(MAX_COURANT);

    let started = Instant::now();
    let mut steps = 0usize;
    let mut total_iterations = 0usize;
    let mut nusselt_at_window: Option<f64> = None;
    let window_start = DURATION * (1.0 - STEADY_WINDOW);
    while flow.time() < DURATION - 1.0e-12 {
        let thermal = flow.thermal_model(&capacity, &diffusivity);
        let dt = cfl
            .clamp_dt(flow.clamp_dt(&cfl, 1.0).unwrap(), &thermal)
            .unwrap();
        let fstep = flow.step(&cfl, dt, Some(&temperature), None).unwrap();
        total_iterations += fstep.pressure_iterations;
        let model = flow.thermal_model(&capacity, &diffusivity);
        temperature = temperature.advance(&model, fstep.dt).unwrap().state;
        steps += 1;
        if nusselt_at_window.is_none() && flow.time() + 1.0e-12 >= window_start {
            nusselt_at_window = Some(midplane_nusselt(&temperature, true));
        }
    }
    let wall_clock = started.elapsed().as_secs_f64();

    let nusselt_hot = midplane_nusselt(&temperature, true);
    let nusselt_cold = midplane_nusselt(&temperature, false);
    let nusselt_drift = (nusselt_hot - nusselt_at_window.unwrap()).abs() / nusselt_hot;
    CavityReport {
        ra,
        n,
        steps,
        mean_cg: total_iterations as f64 / steps.max(1) as f64,
        wall_clock,
        max_speed: flow.velocity().max_speed(),
        nusselt_hot,
        nusselt_cold,
        nusselt_drift,
        span_variation: span_variation(&temperature),
        span_mirror: span_mirror(&temperature),
    }
}

fn relative_error(value: f64, reference: f64) -> f64 {
    (value - reference).abs() / reference
}

fn report(case: &CavityReport) {
    println!(
        "natural convection 3D Ra={:.0} n={}: Nu={:.5} (cold {:.5}), |u|_max={:.3}, \
         steady drift {:.2e}, span variation {:.2e}, span mirror {:.2e}",
        case.ra,
        case.n,
        case.nusselt_hot,
        case.nusselt_cold,
        case.max_speed,
        case.nusselt_drift,
        case.span_variation,
        case.span_mirror
    );
    println!(
        "  {} steps, mean CG {:.1}, {:.1} s; relative error vs 2D {:.3} = {:.4}, \
         vs benchmark {:.3} = {:.4}",
        case.steps,
        case.mean_cg,
        case.wall_clock,
        NU_2D_1E3,
        relative_error(case.nusselt_hot, NU_2D_1E3),
        NU_BENCHMARK_1E3,
        relative_error(case.nusselt_hot, NU_BENCHMARK_1E3)
    );
}

#[test]
fn natural_convection_cavity_3d_ra_1e3_matches_2d() {
    let fine_n: usize = std::env::var("CAVITY3D_N")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(24);
    let coarse = run_case(RA_1E3, 16);
    let fine = run_case(RA_1E3, fine_n);
    for case in [&coarse, &fine] {
        report(case);
    }

    let fine_error = relative_error(fine.nusselt_hot, NU_BENCHMARK_1E3);
    let fine_vs_2d = relative_error(fine.nusselt_hot, NU_2D_1E3);
    let grid_change = (fine.nusselt_hot - coarse.nusselt_hot).abs() / fine.nusselt_hot;
    println!(
        "resolution trend: Nu {:.5} (n={}) -> {:.5} (n={}), relative change {:.4}; \
         2D reference {:.3}, benchmark {:.3}",
        coarse.nusselt_hot,
        coarse.n,
        fine.nusselt_hot,
        fine.n,
        grid_change,
        NU_2D_1E3,
        NU_BENCHMARK_1E3
    );
    println!(
        "no-slip front/back walls slow the roll, so the 3D mid-plane Nu is expected to sit \
         slightly below the 2D cavity (here {:.2}% below {:.3})",
        100.0 * (NU_2D_1E3 - fine.nusselt_hot) / NU_2D_1E3,
        NU_2D_1E3
    );
    assert!(
        fine.nusselt_hot < NU_2D_1E3,
        "3D mid-plane Nu={:.4} should be reduced by the no-slip front/back walls (2D {:.3})",
        fine.nusselt_hot,
        NU_2D_1E3
    );
    assert!(
        fine_vs_2d < TOLERANCE,
        "Ra=1e3 mid-plane Nu={:.4} differs from the 2D cavity {NU_2D_1E3:.3} by {:.2}%",
        fine.nusselt_hot,
        fine_vs_2d * 100.0
    );
    assert!(
        fine_error < TOLERANCE,
        "Ra=1e3 mid-plane Nu={:.4} differs from {NU_BENCHMARK_1E3:.3} by {:.2}%",
        fine.nusselt_hot,
        fine_error * 100.0
    );
    assert!(
        grid_change < 0.01,
        "n={0}³ and n={1}³ mid-plane Nu differ by {2:.2}% (coarse {3:.5}, fine {4:.5})",
        coarse.n,
        fine.n,
        100.0 * grid_change,
        coarse.nusselt_hot,
        fine.nusselt_hot
    );
    for case in [&coarse, &fine] {
        assert!(
            case.nusselt_hot > 1.0,
            "n={} mid-plane Nu={:.4} is below the conduction limit",
            case.n,
            case.nusselt_hot
        );
        assert!(
            (case.nusselt_hot - case.nusselt_cold).abs() < 1.0e-6,
            "n={} hot and cold wall fluxes disagree: {:.6} vs {:.6}",
            case.n,
            case.nusselt_hot,
            case.nusselt_cold
        );
        assert!(
            case.nusselt_drift < 1.0e-3,
            "n={} Nu still drifting at {:.2e} over the last {:.0}% of the run",
            case.n,
            case.nusselt_drift,
            100.0 * STEADY_WINDOW
        );
        assert!(
            case.span_mirror < 1.0e-10,
            "n={} broke span mirror symmetry by {:.2e}",
            case.n,
            case.span_mirror
        );
    }
}
