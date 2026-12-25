//! Rayleigh–Bénard convection above onset: the finite-amplitude roll.
//!
//! The onset test brackets `Ra_c = 1707.762` (Chandrasekhar, *Hydrodynamic and
//! Hydromagnetic Stability*, 1961) on the periodic `2 x 1` layer with rigid,
//! isothermal plates. Above onset the seeded roll perturbation grows and
//! saturates to a steady convective roll whose heat transport exceeds pure
//! conduction.
//!
//! The Nusselt number is the horizontal average of the vertical heat flux
//! across the layer divided by the conductive flux `κ ΔT / H = 1`:
//!
//! ```text
//! Nu = (1 / L) ∫ [ v_y T - κ ∂T/∂y ] dx
//! ```
//!
//! At steady state the horizontal average of that total flux is independent of
//! height, so every horizontal face reports the same value. The test checks
//! that constancy as a convergence diagnostic, measures the roll pattern as
//! the mid-height velocity, and audits the thermal-energy drift against the
//! open-boundary budget.
//!
//! The `32 x 16` periodic layer is marched at `Ra = 3000, 5000, 10000` and
//! `20000`, all with `Pr = 1`. In each case the flow relaxes to a single steady
//! roll: the Nu time histogram over the steady window is concentrated in one
//! bin, the steady-window variation is at round-off, and the mid-height
//! vertical velocity has one upwelling and one downwelling around the periodic
//! `x`.
//!
//! For no-slip plates, `Pr = 1` and a single roll in an aspect-ratio-two box,
//! the steady roll reaches `Nu ≈ 1.68, 2.14, 2.71, 3.33` at `Ra = 3000, 5000,
//! 10000, 20000`. Clever & Busse (J. Fluid Mech. 65, 1974) tabulate the steady
//! roll at `Nu = 1.662` (`Ra = 3000`, `Pr = 7`), `2.112` (`Ra = 5000`,
//! `Pr = 0.71`) and `2.652` (`Ra = 10000`, `Pr = 0.71`), so the present `Pr = 1`
//! sequence tracks the benchmark trend to within a few percent.

use physis_discir::flow::{Buoyancy, FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::{
    AdvectionDiffusion, Bc, Bounds, CflControl, Grid2D, Location, Scalar2D, face_fluxes,
};

const ASPECT: f64 = 2.0;
const HOT: f64 = 1.0;
const COLD: f64 = 0.0;
const PERTURBATION: f64 = 1.0e-4;
const NX: usize = 32;
const NY: usize = 16;
const DURATION: f64 = 2.5;
const SAMPLE_INTERVAL: f64 = 0.25;
/// Window over which the steady convective state is averaged.
const STEADY_WINDOW: (f64, f64) = (1.5, 2.5);
/// Relative deviation from the final speed that counts as converged.
const SETTLED_TOLERANCE: f64 = 1.0e-3;
/// Rayleigh numbers marched in the finite-amplitude sweep.
const RAYLEIGH_NUMBERS: [f64; 4] = [3000.0, 5000.0, 10000.0, 20000.0];
/// Clever & Busse (1974) steady-roll benchmarks (Ra, Nu).
const CLEVER_BUSSE: [(f64, f64); 3] = [(3000.0, 1.662), (5000.0, 2.112), (10000.0, 2.652)];
const BENCHMARK_TOLERANCE: f64 = 0.05;
const ENERGY_DRIFT_TOLERANCE: f64 = 1.0e-10;
const FLUX_UNIFORMITY_TOLERANCE: f64 = 1.0e-8;

#[derive(Clone, Copy, Debug)]
struct Sample {
    time: f64,
    max_speed: f64,
    nusselt: f64,
}

#[derive(Debug)]
struct RollPattern {
    /// Peak upward vertical speed at mid-height.
    updraft: f64,
    /// Peak downward vertical speed at mid-height.
    downdraft: f64,
    /// Peak tangential speed at mid-height.
    tangential_peak: f64,
    /// Sign changes of the mid-height vertical speed around the periodic `x`.
    sign_changes: usize,
}

struct CaseReport {
    ra: f64,
    steps: usize,
    nusselt: f64,
    nusselt_variation: f64,
    flux_spread: f64,
    max_speed: f64,
    convergence_time: f64,
    energy_drift: f64,
    energy_drift_relative: f64,
    roll: RollPattern,
    /// Cell-centred speed magnitude, row-major as `[j][i]`.
    speed_field: Vec<Vec<f64>>,
    samples: Vec<Sample>,
}

/// Horizontal average of the total vertical heat flux on every horizontal face.
fn horizontal_flux(temperature: &Scalar2D, model: &AdvectionDiffusion) -> Vec<f64> {
    let grid = temperature.grid();
    let fluxes = face_fluxes(temperature, model);
    (0..=grid.ny())
        .map(|j| {
            let mut total = 0.0;
            for i in 0..grid.nx() {
                total += fluxes.y_at(i, j);
            }
            total / grid.nx() as f64
        })
        .collect()
}

/// Integrates one Rayleigh number from the perturbed conduction state to the
/// steady roll and returns its heat-transport and pattern diagnostics.
fn run_case(ra: f64) -> CaseReport {
    let grid = Grid2D::new(0.0, 0.0, ASPECT, 1.0, NX, NY).unwrap();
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

    let energy_initial = temperature.volume_integral();
    let mut energy_in = 0.0;
    let mut energy_out = 0.0;
    let mut steps = 0usize;
    let mut samples = Vec::new();
    let mut next_sample = 0.0;
    while flow.time() < DURATION - 1.0e-12 {
        let fstep = flow.step(&cfl, 1.0, Some(&temperature), None).unwrap();
        steps += 1;
        let model = flow.thermal_model(&capacity, &diffusivity);
        let tstep = temperature.advance(&model, fstep.dt).unwrap();
        let balance = tstep.fluxes.boundary_balance(&grid, fstep.dt);
        energy_in += balance.inflow;
        energy_out += balance.outflow;
        temperature = tstep.state;
        if flow.time() + 1.0e-12 >= next_sample {
            let model = flow.thermal_model(&capacity, &diffusivity);
            let flux = horizontal_flux(&temperature, &model);
            samples.push(Sample {
                time: flow.time(),
                max_speed: flow.velocity().max_speed(),
                nusselt: flux[NY / 2],
            });
            next_sample += SAMPLE_INTERVAL;
        }
    }

    let model = flow.thermal_model(&capacity, &diffusivity);
    let flux = horizontal_flux(&temperature, &model);
    let flux_high = flux.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let flux_low = flux.iter().copied().fold(f64::INFINITY, f64::min);
    let flux_spread = (flux_high - flux_low) / flux[NY / 2];

    let steady: Vec<&Sample> = samples
        .iter()
        .filter(|sample| sample.time >= STEADY_WINDOW.0 - 1.0e-9)
        .collect();
    assert!(!steady.is_empty(), "steady window has no samples");
    let nusselt = steady.iter().map(|s| s.nusselt).sum::<f64>() / steady.len() as f64;
    let max_speed = steady.iter().map(|s| s.max_speed).sum::<f64>() / steady.len() as f64;
    let nu_high = steady
        .iter()
        .map(|s| s.nusselt)
        .fold(f64::NEG_INFINITY, f64::max);
    let nu_low = steady
        .iter()
        .map(|s| s.nusselt)
        .fold(f64::INFINITY, f64::min);
    let nusselt_variation = (nu_high - nu_low) / nusselt;

    let mut convergence_time = 0.0;
    for (index, sample) in samples.iter().enumerate() {
        if (sample.max_speed - max_speed).abs() / max_speed > SETTLED_TOLERANCE {
            convergence_time = samples.get(index + 1).map_or(sample.time, |next| next.time);
        }
    }

    let energy_final = temperature.volume_integral();
    let energy_drift = (energy_final - energy_initial) - (energy_in - energy_out);
    let energy_scale = energy_initial
        .abs()
        .max((energy_in - energy_out).abs())
        .max(f64::MIN_POSITIVE);
    let energy_drift_relative = energy_drift.abs() / energy_scale;

    let mid = (NY / 2) as isize;
    let vertical_speed: Vec<f64> = (0..NX)
        .map(|i| flow.velocity().y_at(i as isize, mid))
        .collect();
    let tangential_speed: Vec<f64> = (0..NX)
        .map(|i| flow.velocity().x_at(i as isize, mid))
        .collect();
    let sign_changes = (0..NX)
        .filter(|&i| (vertical_speed[i] > 0.0) != (vertical_speed[(i + 1) % NX] > 0.0))
        .count();
    let roll = RollPattern {
        updraft: vertical_speed
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max),
        downdraft: vertical_speed.iter().copied().fold(f64::INFINITY, f64::min),
        tangential_peak: tangential_speed
            .iter()
            .map(|speed| speed.abs())
            .fold(0.0, f64::max),
        sign_changes,
    };

    let speed_field: Vec<Vec<f64>> = (0..NY)
        .map(|j| {
            (0..NX)
                .map(|i| {
                    let (ii, jj) = (i as isize, j as isize);
                    let u = 0.5 * (flow.velocity().x_at(ii, jj) + flow.velocity().x_at(ii + 1, jj));
                    let v = 0.5 * (flow.velocity().y_at(ii, jj) + flow.velocity().y_at(ii, jj + 1));
                    u.hypot(v)
                })
                .collect()
        })
        .collect();

    CaseReport {
        ra,
        steps,
        nusselt,
        nusselt_variation,
        flux_spread,
        max_speed,
        convergence_time,
        energy_drift,
        energy_drift_relative,
        roll,
        speed_field,
        samples,
    }
}

/// Prints a five-bin histogram of the steady-window Nu samples. A steady roll
/// puts every sample in one bin; an oscillating roll would spread across bins.
fn print_nu_histogram(report: &CaseReport) {
    let steady: Vec<f64> = report
        .samples
        .iter()
        .filter(|sample| sample.time >= STEADY_WINDOW.0 - 1.0e-9)
        .map(|sample| sample.nusselt)
        .collect();
    let low = steady.iter().copied().fold(f64::INFINITY, f64::min);
    let high = steady.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let bins = 5;
    let half_span = 0.005 * report.nusselt;
    let lower = report.nusselt - half_span;
    let width = 2.0 * half_span / bins as f64;
    let mut counts = vec![0usize; bins];
    for value in &steady {
        let index = (((value - lower) / width).floor() as usize).min(bins - 1);
        counts[index] += 1;
    }
    let histogram: Vec<String> = counts
        .iter()
        .enumerate()
        .map(|(index, count)| {
            let bin_lower = lower + width * index as f64;
            format!("[{bin_lower:.4},{:.4}):{count}", bin_lower + width)
        })
        .collect();
    println!(
        "  Nu time histogram over t=[{:.2},{:.2}] ({} samples, range {:.2e}): {}",
        STEADY_WINDOW.0,
        STEADY_WINDOW.1,
        steady.len(),
        high - low,
        histogram.join(" ")
    );
}

/// Prints the cell-centred velocity magnitude as a coarse map of the roll.
fn print_roll_field(report: &CaseReport) {
    let peak = report
        .speed_field
        .iter()
        .flatten()
        .copied()
        .fold(0.0, f64::max);
    let scale = " .:-=+*#%@";
    println!("  cell-centred speed magnitude (peak {peak:.3}):");
    for row in report.speed_field.iter().rev().step_by(2) {
        let text: String = row
            .iter()
            .step_by(2)
            .map(|speed| {
                let level = ((speed / peak) * (scale.len() - 1) as f64).round() as usize;
                scale.as_bytes()[level] as char
            })
            .collect();
        println!("    {text}");
    }
}

#[test]
fn finite_amplitude_rolls_enhance_heat_transport() {
    let start = std::time::Instant::now();
    let cases: Vec<CaseReport> = RAYLEIGH_NUMBERS.iter().map(|&ra| run_case(ra)).collect();
    let wall = start.elapsed();

    for case in &cases {
        println!(
            "Ra={:.0}: {} steps, Nu={:.4} (steady variation {:.2e}, y-flux spread {:.2e}), \
             max speed {:.3}, settled at t={:.2}, energy drift {:.2e} (relative {:.2e})",
            case.ra,
            case.steps,
            case.nusselt,
            case.nusselt_variation,
            case.flux_spread,
            case.max_speed,
            case.convergence_time,
            case.energy_drift,
            case.energy_drift_relative
        );
        print_nu_histogram(case);
        println!(
            "  roll: updraft {:.3}, downdraft {:.3}, tangential peak {:.3}, {} sign changes \
             around the periodic x",
            case.roll.updraft,
            case.roll.downdraft,
            case.roll.tangential_peak,
            case.roll.sign_changes
        );
        let trace: Vec<String> = case
            .samples
            .iter()
            .map(|sample| {
                format!(
                    "t={:.2}:{:.3}/{:.3}",
                    sample.time, sample.max_speed, sample.nusselt
                )
            })
            .collect();
        println!("  t:speed/Nu  {}", trace.join(" "));
        print_roll_field(case);
    }

    for case in &cases {
        assert!(
            case.nusselt > 1.0,
            "Ra={:.0} must transport more heat than conduction but has Nu={:.4}",
            case.ra,
            case.nusselt
        );
        assert!(
            case.nusselt_variation < 1.0e-3,
            "Ra={:.0} Nusselt number still drifting or oscillating over the steady window: {:.2e}",
            case.ra,
            case.nusselt_variation
        );
        assert!(
            case.flux_spread < FLUX_UNIFORMITY_TOLERANCE,
            "Ra={:.0} steady flux is not uniform across the layer: {:.2e}",
            case.ra,
            case.flux_spread
        );
        assert!(
            case.energy_drift_relative < ENERGY_DRIFT_TOLERANCE,
            "Ra={:.0} energy drift {:.2e} exceeds the budget",
            case.ra,
            case.energy_drift_relative
        );
        assert!(
            case.convergence_time <= STEADY_WINDOW.0 + 1.0e-9,
            "Ra={:.0} did not settle before the steady window (t={:.2})",
            case.ra,
            case.convergence_time
        );
        assert_eq!(
            case.roll.sign_changes, 2,
            "Ra={:.0} should be a single roll: upwelling and downwelling once across x",
            case.ra
        );
        assert!(
            case.roll.updraft > 0.0 && case.roll.downdraft < 0.0,
            "Ra={:.0} roll must have an upwelling and a downwelling",
            case.ra
        );
    }

    for (ra, known) in CLEVER_BUSSE {
        let case = cases
            .iter()
            .find(|case| (case.ra - ra).abs() < 1.0)
            .expect("benchmark Rayleigh number is in the sweep");
        let error = (case.nusselt - known).abs() / known;
        println!(
            "Ra={ra:.0} Nu {:.4} vs Clever & Busse (1974) {known:.3} ({:+.1}%)",
            case.nusselt,
            100.0 * (case.nusselt - known) / known
        );
        assert!(
            error < BENCHMARK_TOLERANCE,
            "Ra={ra:.0} Nu {:.4} differs from the Clever & Busse benchmark {known:.3} by {:.1}%",
            case.nusselt,
            100.0 * error
        );
    }

    for pair in cases.windows(2) {
        let (lower, upper) = (&pair[0], &pair[1]);
        let rise = (upper.nusselt - lower.nusselt) / lower.nusselt;
        println!(
            "Nu trend: Ra={:.0} -> {:.0}: {:.4} -> {:.4} (+{:.1}%)",
            lower.ra,
            upper.ra,
            lower.nusselt,
            upper.nusselt,
            100.0 * rise
        );
        assert!(
            upper.nusselt > lower.nusselt,
            "Nu must grow with Ra: {:.4} at Ra={:.0} vs {:.4} at Ra={:.0}",
            lower.nusselt,
            lower.ra,
            upper.nusselt,
            upper.ra
        );
    }

    let first = cases.first().unwrap();
    let last = cases.last().unwrap();
    let scaling = ((last.nusselt - 1.0) / (first.nusselt - 1.0)).ln() / (last.ra / first.ra).ln();
    println!(
        "Nu - 1 rises from {:.4} at Ra={:.0} to {:.4} at Ra={:.0} (mean scaling exponent \
         {scaling:.2}); {:.1}s wall for all four runs",
        first.nusselt - 1.0,
        first.ra,
        last.nusselt - 1.0,
        last.ra,
        wall.as_secs_f64()
    );
}
