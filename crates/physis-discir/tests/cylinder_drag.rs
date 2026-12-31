//! Flow past a circular cylinder at Re = 20, Re = 40, Re = 100 and Re = 200 in a plane
//! channel with a parabolic (Poiseuille) inlet and a zero-gradient outlet.
//!
//! The geometry is the Schäfer & Turek (1996) channel: `2.2 × 0.41` with a
//! `D = 0.1` cylinder centred at `(0.2, 0.2)`, no-slip channel walls at
//! `y = 0` and `y = 0.41`, and `U = 1`, so `ν = U D / Re` is `0.0025` at
//! `Re = 40`, `0.001` at `Re = 100` and `0.0005` at `Re = 200` and the
//! blockage ratio is `D/H ≈ 0.244`. The cylinder is a Brinkman penalized
//! region; the drag and lift forces are the reactions to the momentum the
//! fluid loses to the body,
//!
//! ```text
//! F = -(drag_impulse + body_pressure_impulse) / dt,
//! ```
//!
//! which is the discrete momentum balance of the immersed interface. The
//! Strouhal number is measured from the zero crossings of the lift.
//!
//! References:
//!
//! * M. Schäfer, S. Turek et al., “Benchmark computations of laminar flow
//!   around a cylinder”, Notes on Numerical Fluid Mechanics 48 (1996) 547–566
//!   (DFG 2D-2): channel `2.2 × 0.41`, `D = 0.1`, parabolic inlet with mean
//!   `U = 1`, `Re = 100`. Published results: `c_D,max` 3.22–3.24 and `St`
//!   0.295–0.305.
//! * Unconfined 2D cylinder at `Re = 40` is steady (Tritton 1959; Fornberg
//!   1985): `c_D ≈ 1.5–1.6` and no vortex shedding.
//! * Unconfined 2D cylinder at `Re = 100` (Williamson 1996; Norberg 2003):
//!   `c_D ≈ 1.34` and `St ≈ 0.165`; at `Re = 200`, `c_D ≈ 1.30` and
//!   `St ≈ 0.20`.
//!
//! The inlet is the benchmark's Poiseuille profile, `u(y) = 6 U (y/H)(1 -
//! y/H)` with mean `U = 1`. The published drag is the peak over a shedding
//! period, so the tests compare the peak. Measured at `Re = 100`:
//!
//! | cells per diameter | mean Cd | peak Cd | St |
//! | --- | --- | --- | --- |
//! | 6 (`cylinder_at_re_100`) | 3.36 | 3.39 | 0.280 |
//! | 12 (`cylinder_at_re_100_refined`, ignored) | 3.44 | 3.51 | 0.290 |
//! | 24 (`cylinder_at_re_100_converged`, ignored) | 3.21 | 3.26 | 0.302 |
//!
//! The excess on the coarse grids is discretisation error next to the cylinder.
//! The advection limiter falls back towards first order in the thin layer at
//! the surface: at 12 cells per diameter, another limiter within a quarter
//! diameter of the surface moves the mean drag by 0.1 to 0.3, and by 0.01
//! everywhere else. The staircase outline is worth up to 3 % (a shift of the
//! cylinder by half a cell) and the first-order time step about 1 %. The penalty
//! time, the pressure tolerance and the outlet do not matter: each moves the drag
//! by less than 0.1 %. The `Re = 200` case uses the same
//! parabolic inlet and `132 × 25` grid; higher Reynolds number raises the
//! shedding frequency and strengthens the wake relative to `Re = 100`. The
//! `Re = 20` and `Re = 100` drags are held to the published values, the others
//! to wide bands around the measured ones.

use physis_discir::flow::{Brinkman, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{CflControl, Grid2D, Region};
use std::time::Instant;

const CHANNEL_LENGTH: f64 = 2.2;
const CHANNEL_HEIGHT: f64 = 0.41;
const DIAMETER: f64 = 0.1;
const CENTRE: [f64; 2] = [0.2, 0.2];
const INFLOW: f64 = 1.0;
const VISCOSITY_RE40: f64 = 2.5e-3;
const VISCOSITY: f64 = 1.0e-3;
const VISCOSITY_RE200: f64 = 5.0e-4;
const PENALTY_TIME: f64 = 1.0e-4;
const MAX_COURANT: f64 = 0.9;
const PRESSURE_TOLERANCE: f64 = 1.0e-8;

/// Middle of the published ranges of the peak drag and the Strouhal number in
/// the confined channel (Schäfer & Turek 1996, DFG 2D-2, parabolic inlet).
const LITERATURE_CONFINED_PEAK_CD: f64 = 3.23;
const LITERATURE_CONFINED_ST: f64 = 0.30;
/// Published steady drag at `Re = 20` (Schäfer & Turek 1996, DFG 2D-1).
const LITERATURE_CONFINED_CD_RE20: f64 = 5.5795;
/// Unconfined `Re = 40` steady cylinder (Tritton 1959; Fornberg 1985).
const LITERATURE_UNCONFINED_CD_RE40: f64 = 1.55;
/// Unconfined `Re = 100` cylinder (Williamson 1996; Norberg 2003).
const LITERATURE_UNCONFINED_CD: f64 = 1.34;
const LITERATURE_UNCONFINED_ST: f64 = 0.165;
/// Unconfined `Re = 200` cylinder (Williamson 1996; Norberg 2003): the
/// vortex street is stronger and the Strouhal number approaches 0.20.
const LITERATURE_UNCONFINED_CD_RE200: f64 = 1.30;
const LITERATURE_UNCONFINED_ST_RE200: f64 = 0.20;

struct SteadyCylinderReport {
    cells_per_diameter: f64,
    cd: f64,
    cd_viscous: f64,
    cd_pressure: f64,
    cd_drift: f64,
    cl_steady: f64,
    cl_oscillation_early: f64,
    cl_oscillation_late: f64,
    max_divergence: f64,
    mean_pressure_iterations: f64,
}

fn run_steady(nx: usize, ny: usize, viscosity: f64, duration: f64) -> SteadyCylinderReport {
    let grid = Grid2D::new(0.0, 0.0, CHANNEL_LENGTH, CHANNEL_HEIGHT, nx, ny).unwrap();
    let body = Region::disk(&grid, CENTRE, DIAMETER / 2.0);
    let config = FlowConfig::new(viscosity)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(INFLOW)
        .with_brinkman(Brinkman::new(PENALTY_TIME))
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, _| [INFLOW, 0.0]);

    let cfl = CflControl::new(MAX_COURANT);
    let scale = 0.5 * INFLOW * INFLOW * DIAMETER;
    let mut cd = Vec::new();
    let mut cd_viscous = Vec::new();
    let mut cd_pressure = Vec::new();
    let mut cl = Vec::new();
    let mut total_iterations = 0usize;
    let mut worst_divergence: f64 = 0.0;
    // Step at the CFL limit rather than truncating the final step to the
    // remaining budget: a tiny trailing `dt` amplifies the force estimate.
    while flow.time() < duration {
        let step = flow.step(&cfl, duration, None, Some(&body)).unwrap();
        total_iterations += step.pressure_iterations;
        worst_divergence = worst_divergence.max(step.max_divergence);
        let viscous = -step.impulse.drag[0] / step.dt / scale;
        let pressure = -step.body_pressure_impulse[0] / step.dt / scale;
        let lift = -(step.impulse.drag[1] + step.body_pressure_impulse[1]) / step.dt / scale;
        cd_viscous.push(viscous);
        cd_pressure.push(pressure);
        cd.push(viscous + pressure);
        cl.push(lift);
    }

    let n = cd.len();
    let quarter = (n / 4).max(1);
    let mean = |series: &[f64]| series.iter().sum::<f64>() / series.len() as f64;
    let cd_steady = mean(&cd[n - quarter..]);
    let cd_previous = mean(&cd[n - 2 * quarter..n - quarter]);
    let cl_steady = mean(&cl[n - quarter..]);
    let oscillation = |series: &[f64]| {
        series
            .iter()
            .map(|value| (value - cl_steady).abs())
            .fold(0.0, f64::max)
    };

    SteadyCylinderReport {
        cells_per_diameter: DIAMETER / grid.dx(),
        cd: cd_steady,
        cd_viscous: mean(&cd_viscous[n - quarter..]),
        cd_pressure: mean(&cd_pressure[n - quarter..]),
        cd_drift: (cd_steady - cd_previous).abs(),
        cl_steady,
        cl_oscillation_early: oscillation(&cl[..quarter]),
        cl_oscillation_late: oscillation(&cl[n - quarter..]),
        max_divergence: worst_divergence,
        mean_pressure_iterations: total_iterations as f64 / n as f64,
    }
}

struct CylinderReport {
    cells_per_diameter: f64,
    cd: f64,
    cd_peak: f64,
    cd_viscous: f64,
    cd_pressure: f64,
    cl_mean: f64,
    cl_min: f64,
    cl_max: f64,
    strouhal: Option<f64>,
    crossings: usize,
    max_divergence: f64,
    mean_pressure_iterations: f64,
    wall_seconds: f64,
}

fn run(length: f64, nx: usize, ny: usize, viscosity: f64, duration: f64) -> CylinderReport {
    let grid = Grid2D::new(0.0, 0.0, length, CHANNEL_HEIGHT, nx, ny).unwrap();
    let body = Region::disk(&grid, CENTRE, DIAMETER / 2.0);
    let config = FlowConfig::new(viscosity)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_parabolic_inflow(INFLOW)
        .with_brinkman(Brinkman::new(PENALTY_TIME))
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, y| [parabolic_inlet(y, INFLOW), 0.0]);

    let started = Instant::now();
    let cfl = CflControl::new(MAX_COURANT);
    let scale = 0.5 * INFLOW * INFLOW * DIAMETER;
    let mut time = Vec::new();
    let mut cd = Vec::new();
    let mut cd_viscous = Vec::new();
    let mut cd_pressure = Vec::new();
    let mut cl = Vec::new();
    let mut total_iterations = 0usize;
    let mut worst_divergence: f64 = 0.0;
    let mut worst_slip: f64 = 0.0;
    while flow.time() < duration {
        let step = flow
            .step(&cfl, duration - flow.time(), None, Some(&body))
            .unwrap();
        total_iterations += step.pressure_iterations;
        worst_divergence = worst_divergence.max(step.max_divergence);
        worst_slip = worst_slip.max(step.slip_speed);
        let viscous = -step.impulse.drag[0] / step.dt / scale;
        let pressure = -step.body_pressure_impulse[0] / step.dt / scale;
        let lift = -(step.impulse.drag[1] + step.body_pressure_impulse[1]) / step.dt / scale;
        time.push(flow.time());
        cd_viscous.push(viscous);
        cd_pressure.push(pressure);
        cd.push(viscous + pressure);
        cl.push(lift);
    }
    let wall_seconds = started.elapsed().as_secs_f64();

    let half = cd.len() / 2;
    let mean = |series: &[f64]| series.iter().sum::<f64>() / series.len() as f64;
    let tail_mean = |series: &[f64]| mean(&series[half..]);
    let cd_tail = tail_mean(&cd);
    let cd_peak = cd[half..].iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let cd_viscous_tail = tail_mean(&cd_viscous);
    let cd_pressure_tail = tail_mean(&cd_pressure);
    let cl_tail = &cl[half..];
    let cl_mean = mean(cl_tail);
    let cl_min = cl_tail.iter().cloned().fold(f64::INFINITY, f64::min);
    let cl_max = cl_tail.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    // Shedding period from upward crossings of the mean lift, ignoring the
    // initial transient (first 25 % of the run).
    let settle = 0.25 * duration;
    let crossings: Vec<f64> = upward_crossings(&time, &cl, cl_mean)
        .into_iter()
        .filter(|t| *t > settle)
        .collect();
    let strouhal = if crossings.len() >= 2 {
        let period = (crossings.last().unwrap() - crossings[0]) / (crossings.len() - 1) as f64;
        Some(DIAMETER / (period * INFLOW))
    } else {
        None
    };

    CylinderReport {
        cells_per_diameter: DIAMETER / grid.dx(),
        cd: cd_tail,
        cd_peak,
        cd_viscous: cd_viscous_tail,
        cd_pressure: cd_pressure_tail,
        cl_mean,
        cl_min,
        cl_max,
        strouhal,
        crossings: crossings.len(),
        max_divergence: worst_divergence,
        mean_pressure_iterations: total_iterations as f64 / cd.len() as f64,
        wall_seconds,
    }
}

fn upward_crossings(time: &[f64], signal: &[f64], level: f64) -> Vec<f64> {
    let mut crossings = Vec::new();
    for window in 0..signal.len().saturating_sub(1) {
        let a = signal[window] - level;
        let b = signal[window + 1] - level;
        if a < 0.0 && b >= 0.0 {
            let fraction = -a / (b - a);
            crossings.push(time[window] + fraction * (time[window + 1] - time[window]));
        }
    }
    crossings
}

/// Poiseuille velocity profile in the channel height with mean `mean`.
fn parabolic_inlet(y: f64, mean: f64) -> f64 {
    let normalized = y / CHANNEL_HEIGHT;
    6.0 * mean * normalized * (1.0 - normalized)
}

/// The steady DFG 2D-1 case has a drag known to four digits, so it can hold the
/// solver to a value instead of a band. An inlet that loses the momentum of its
/// first cell misses it by 3.6 % on this grid.
#[test]
fn cylinder_at_re_20_matches_the_benchmark_drag() {
    let grid = Grid2D::new(0.0, 0.0, CHANNEL_LENGTH, CHANNEL_HEIGHT, 134, 25).unwrap();
    let body = Region::disk(&grid, CENTRE, DIAMETER / 2.0);
    let config = FlowConfig::new(INFLOW * DIAMETER / 20.0)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_parabolic_inflow(INFLOW)
        .with_brinkman(Brinkman::new(PENALTY_TIME))
        .with_pressure_tolerance(PRESSURE_TOLERANCE);
    let mut flow = IncompressibleFlow::new(grid, config).unwrap();
    flow.set_velocity_fn(|_, y| [parabolic_inlet(y, INFLOW), 0.0]);
    let cfl = CflControl::new(MAX_COURANT);
    let mut cd = 0.0;
    while flow.time() < 2.5 {
        let step = flow.step(&cfl, 1.0, None, Some(&body)).unwrap();
        cd = -(step.impulse.drag[0] + step.body_pressure_impulse[0])
            / step.dt
            / (0.5 * INFLOW * INFLOW * DIAMETER);
    }
    println!("cylinder Re=20: Cd = {cd:.4}, published {LITERATURE_CONFINED_CD_RE20}");
    assert!((cd / LITERATURE_CONFINED_CD_RE20 - 1.0).abs() < 0.025);
}

#[test]
fn cylinder_at_re_40_has_steady_wake() {
    let report = run_steady(132, 25, VISCOSITY_RE40, 6.0);
    println!(
        "cylinder Re=40, {:.1} cells/D:\n  \
         Cd = {:.4} (pressure {:.4}, viscous {:.4}), drift {:.2e}\n  \
         Cl steady {:.4}, oscillation early {:.4} -> late {:.2e}\n  \
         max |div v| = {:.2e}, mean CG = {:.1}",
        report.cells_per_diameter,
        report.cd,
        report.cd_pressure,
        report.cd_viscous,
        report.cd_drift,
        report.cl_steady,
        report.cl_oscillation_early,
        report.cl_oscillation_late,
        report.max_divergence,
        report.mean_pressure_iterations,
    );
    println!(
        "  literature: unconfined Re=40 (Tritton 1959; Fornberg 1985) Cd = {:.2}, steady wake; \
         the confined uniform-inlet channel (D/H = {:.3}) raises drag",
        LITERATURE_UNCONFINED_CD_RE40,
        DIAMETER / CHANNEL_HEIGHT,
    );

    // Confinement (D/H ≈ 0.244) and the uniform inlet push the drag well above
    // the unconfined 1.5–1.6 reference. A 6-cell/D grid limits the resolution.
    assert!(
        report.cd > LITERATURE_UNCONFINED_CD_RE40 * 1.5,
        "Cd {:.4} is not above the unconfined value {LITERATURE_UNCONFINED_CD_RE40}",
        report.cd
    );
    assert!(
        (2.5..=4.0).contains(&report.cd),
        "Cd {:.4} fell outside the resolution-limited band 2.5–4.0",
        report.cd
    );
    // Steady state: the late-quarter Cd agrees with the preceding quarter.
    assert!(
        report.cd_drift < 0.01,
        "Cd drift {:.2e} over the sampled window is too large for a steady wake",
        report.cd_drift
    );
    // Steady wake: the lift settles to a constant (nonzero because the cylinder
    // centre at y = 0.2 sits below the channel midplane y = 0.205) and its
    // oscillation rings down from the initial transient.
    assert!(
        report.cl_oscillation_late < 0.01,
        "late lift oscillation {:.2e} indicates an unsteady wake",
        report.cl_oscillation_late
    );
    assert!(
        report.cl_oscillation_early > 5.0 * report.cl_oscillation_late.max(1.0e-12),
        "lift oscillation did not decay: early {:.4}, late {:.2e}",
        report.cl_oscillation_early,
        report.cl_oscillation_late
    );
    assert!(
        report.max_divergence < 0.05,
        "max |div v| {:.2e} exceeds 0.05",
        report.max_divergence
    );
}

#[test]
fn cylinder_at_re_100() {
    let report = run(CHANNEL_LENGTH, 132, 25, VISCOSITY, 3.5);
    print_cylinder_report(&report);
    check_cylinder(&report);
}

/// The same benchmark at about 12 cells per diameter. It is ignored by default
/// because it takes a few minutes even in release; run it with
///
/// ```text
/// cargo test --release -p physis-discir --test cylinder_drag -- --ignored
/// ```
#[test]
#[ignore = "12 cells/D benchmark; run in release with --ignored"]
fn cylinder_at_re_100_refined() {
    let report = run(CHANNEL_LENGTH, 264, 49, VISCOSITY, 3.5);
    print_cylinder_report(&report);
    check_cylinder(&report);
    assert!(
        report.cells_per_diameter > 11.5,
        "expected about 12 cells per diameter, got {:.1}",
        report.cells_per_diameter
    );
    let strouhal = report.strouhal.expect("the wake did not shed periodically");
    assert!(
        (0.28..=0.32).contains(&strouhal),
        "refined St {strouhal:.4} fell outside the band 0.28–0.32 around 0.30"
    );
}

/// The same benchmark at about 24 cells per diameter, where the drag has reached
/// the published value. The channel is cut to half its length, which moves the
/// drag by less than 0.001 on the coarse grid. It is ignored by default because
/// it takes more than ten minutes in release.
#[test]
#[ignore = "24 cells/D benchmark; takes over ten minutes in release"]
fn cylinder_at_re_100_converged() {
    let report = run(CHANNEL_LENGTH / 2.0, 264, 98, VISCOSITY, 3.5);
    print_cylinder_report(&report);
    check_cylinder(&report);
    assert!(report.cells_per_diameter > 23.5);
    let strouhal = report.strouhal.expect("the wake did not shed periodically");
    assert!(
        (report.cd_peak / LITERATURE_CONFINED_PEAK_CD - 1.0).abs() < 0.02,
        "peak Cd {:.4} is more than 2 % from {LITERATURE_CONFINED_PEAK_CD}",
        report.cd_peak
    );
    assert!(
        (0.295..=0.305).contains(&strouhal),
        "St {strouhal:.4} is outside the published 0.295–0.305"
    );
}

fn print_cylinder_report(report: &CylinderReport) {
    let strouhal = report.strouhal.expect("the wake did not shed periodically");
    println!(
        "cylinder Re=100, {:.1} cells/D:\n  \
         Cd mean {:.4} (pressure {:.4}, viscous {:.4}), peak {:.4}\n  \
         Cl mean {:.4}, range [{:.4}, {:.4}]\n  \
         St = {:.4} from {} crossings\n  \
         max |div v| = {:.2e}, mean CG = {:.1}, wall {:.1} s",
        report.cells_per_diameter,
        report.cd,
        report.cd_pressure,
        report.cd_viscous,
        report.cd_peak,
        report.cl_mean,
        report.cl_min,
        report.cl_max,
        strouhal,
        report.crossings,
        report.max_divergence,
        report.mean_pressure_iterations,
        report.wall_seconds,
    );
    println!(
        "  literature: confined DFG 2D-2 (parabolic inlet) peak Cd = {:.2}, St = {:.2}; \
         unconfined Re=100 Cd = {:.2}, St = {:.3}",
        LITERATURE_CONFINED_PEAK_CD,
        LITERATURE_CONFINED_ST,
        LITERATURE_UNCONFINED_CD,
        LITERATURE_UNCONFINED_ST,
    );
}

fn check_cylinder(report: &CylinderReport) {
    let strouhal = report.strouhal.expect("the wake did not shed periodically");
    // Confined flow raises drag and shedding frequency well above the
    // unconfined values; the channel walls are doing real work.
    assert!(
        report.cd > LITERATURE_UNCONFINED_CD * 1.3,
        "Cd {:.4} is not above the unconfined value {LITERATURE_UNCONFINED_CD}",
        report.cd
    );
    assert!(
        strouhal > LITERATURE_UNCONFINED_ST * 1.15,
        "St {strouhal:.4} is not above the unconfined value {LITERATURE_UNCONFINED_ST}"
    );
    // The peak is 5 % above the published one at 6 cells per diameter and 9 %
    // at 12; see the header for where that comes from.
    assert!(
        (report.cd_peak / LITERATURE_CONFINED_PEAK_CD - 1.0).abs() < 0.1,
        "peak Cd {:.4} is more than 10 % from {LITERATURE_CONFINED_PEAK_CD}",
        report.cd_peak
    );
    assert!(
        (0.20..=0.31).contains(&strouhal),
        "St {strouhal:.4} fell outside the resolution-limited band 0.20–0.31"
    );
    assert!(
        report.cl_max - report.cl_min > 0.3,
        "lift swing {:.4} is too small for a vortex street",
        report.cl_max - report.cl_min
    );
    assert!(
        report.crossings >= 5,
        "only {} lift crossings over the sampled window",
        report.crossings
    );
    assert!(
        report.max_divergence < 0.05,
        "max |div v| {:.2e} exceeds 0.05",
        report.max_divergence
    );
}

#[test]
fn cylinder_at_re_200() {
    let report = run(CHANNEL_LENGTH, 132, 25, VISCOSITY_RE200, 8.0);
    let strouhal = report.strouhal.expect("the wake did not shed periodically");
    println!(
        "cylinder Re=200, {:.1} cells/D:\n  \
         Cd = {:.4} (pressure {:.4}, viscous {:.4})\n  \
         Cl mean {:.4}, range [{:.4}, {:.4}]\n  \
         St = {:.4} from {} crossings\n  \
         max |div v| = {:.2e}, mean CG = {:.1}",
        report.cells_per_diameter,
        report.cd,
        report.cd_pressure,
        report.cd_viscous,
        report.cl_mean,
        report.cl_min,
        report.cl_max,
        strouhal,
        report.crossings,
        report.max_divergence,
        report.mean_pressure_iterations,
    );
    println!(
        "  literature: unconfined Re=200 (Williamson 1996; Norberg 2003) Cd = {:.2}, St = {:.3}; \
         confined flow raises both",
        LITERATURE_UNCONFINED_CD_RE200, LITERATURE_UNCONFINED_ST_RE200,
    );

    // The confined parabolic-inlet flow sheds well above the unconfined value.
    assert!(
        report.cd > LITERATURE_UNCONFINED_CD_RE200 * 1.2,
        "Cd {:.4} is not above the unconfined value {LITERATURE_UNCONFINED_CD_RE200}",
        report.cd
    );
    assert!(
        strouhal > LITERATURE_UNCONFINED_ST_RE200 * 1.1,
        "St {strouhal:.4} is not above the unconfined value {LITERATURE_UNCONFINED_ST_RE200}"
    );
    // Resolution-limited band around the coarse-grid confined solution at
    // 6 cells/D; numerical diffusion damps the wake relative to a fine grid.
    assert!(
        (1.5..=3.5).contains(&report.cd),
        "Cd {:.4} fell outside the resolution-limited band 1.5–3.5",
        report.cd
    );
    assert!(
        (0.20..=0.32).contains(&strouhal),
        "St {strouhal:.4} fell outside the resolution-limited band 0.20–0.32"
    );
    assert!(
        report.cl_max - report.cl_min > 0.5,
        "lift swing {:.4} is too small for the stronger Re=200 vortex street",
        report.cl_max - report.cl_min
    );
    assert!(
        report.crossings >= 8,
        "only {} lift crossings over the sampled window",
        report.crossings
    );
    assert!(
        report.max_divergence < 0.05,
        "max |div v| {:.2e} exceeds 0.05",
        report.max_divergence
    );
}

/// A uniform stream through a slip channel with an inflow and an outflow stays
/// uniform: the inlet pins `u = U`, the outlet copies the interior, and the
/// projection keeps the divergence at round-off.
#[test]
fn uniform_stream_passes_through_the_inlet_and_outlet() {
    let grid = Grid2D::new(0.0, 0.0, 2.0, 1.0, 32, 16).unwrap();
    let bounds = FlowBounds {
        left: physis_discir::flow::FlowBc::Inflow,
        right: physis_discir::flow::FlowBc::Outflow,
        bottom: physis_discir::flow::FlowBc::Periodic,
        top: physis_discir::flow::FlowBc::Periodic,
    };
    let speed = 0.7;
    let config = FlowConfig::new(1.0e-2)
        .with_bounds(bounds)
        .with_inflow_velocity(speed);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, _| [speed, 0.0]);

    let cfl = CflControl::default();
    let mut worst_divergence = 0.0f64;
    for _ in 0..20 {
        let step = flow.step(&cfl, 0.05, None, None).unwrap();
        worst_divergence = worst_divergence.max(step.max_divergence);
    }
    let (nx, ny) = (grid.nx(), grid.ny());
    let mut worst_error = 0.0f64;
    for j in 0..ny {
        for i in 0..=nx {
            let error = (flow.velocity().x.value(i as isize, j as isize) - speed).abs();
            worst_error = worst_error.max(error);
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            worst_error = worst_error.max(flow.velocity().y.value(i as isize, j as isize).abs());
        }
    }
    println!(
        "uniform inflow/outflow: worst |u - U| = {worst_error:.2e}, max |div v| = {worst_divergence:.2e}"
    );
    assert!(
        worst_error < 1.0e-10,
        "the uniform stream drifted by {worst_error:.2e}"
    );
    assert!(
        worst_divergence < 1.0e-10,
        "the projection left divergence {worst_divergence:.2e}"
    );
}

/// A parabolic inlet pins the Poiseuille profile at the inlet faces: zero at
/// the walls, `3/2 U` on the centreline, and mean `U` across the channel.
#[test]
fn parabolic_inlet_prescribes_the_channel_profile() {
    let grid = Grid2D::new(0.0, 0.0, CHANNEL_LENGTH, CHANNEL_HEIGHT, 64, 32).unwrap();
    let config = FlowConfig::new(VISCOSITY)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_parabolic_inflow(INFLOW);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|_, y| [parabolic_inlet(y, INFLOW), 0.0]);

    let cfl = CflControl::default();
    for _ in 0..5 {
        flow.step(&cfl, 0.002, None, None).unwrap();
    }

    let mut mean = 0.0;
    let mut worst_error = 0.0f64;
    let mut centreline = 0.0f64;
    for j in 0..grid.ny() {
        let y = (j as f64 + 0.5) * grid.dy();
        let expected = parabolic_inlet(y, INFLOW);
        let actual = flow.velocity().x.value(0, j as isize);
        worst_error = worst_error.max((actual - expected).abs());
        mean += actual;
        if j == grid.ny() / 2 {
            centreline = actual;
        }
    }
    mean /= grid.ny() as f64;
    println!(
        "parabolic inlet: mean {mean:.4}, centreline {centreline:.4}, \
         worst profile error {worst_error:.2e}"
    );
    assert!(
        worst_error < 1.0e-10,
        "the inlet profile drifted by {worst_error:.2e}"
    );
    assert!(
        (mean - INFLOW).abs() < 2.0e-2,
        "the inlet mean {mean:.4} is not U = {INFLOW}"
    );
    assert!(
        centreline > 1.45,
        "the centreline speed {centreline:.4} is not near 3/2 U"
    );
}
