//! Scalar damage, fracture-energy accounting and an MPM tension test.
//!
//! The material is a neo-Hookean solid whose stiffness is degraded by a
//! per-particle damage `d ∈ [0, 1]` driven by tensile strain. The model is only
//! credible if it (a) never heals, (b) fails at the tensile strength, (c) spends
//! `G_c × A` of energy to open the crack, and (d) stays bounded. The tests below
//! check each, and report the mesh study honestly rather than hiding the drift.

use physis_discir::Grid3D;
use physis_mpm::damage::{
    FractureBody, FractureConfig, FractureParams, Grips, equivalent_tensile_strain,
    max_principal_stretch,
};
use physis_mpm::{Mat3, NeoHookean, block};

const DENSITY: f64 = 1000.0;
const POISSON: f64 = 0.3;
const YOUNGS: f64 = 1.0e4;
const TENSILE_STRENGTH: f64 = 200.0;
const FRACTURE_ENERGY: f64 = 1.6;
const BAND_WIDTH: f64 = 0.05;
const LENGTH: f64 = 0.2;
const WIDTH: f64 = 0.06;
const PULL_SPEED: f64 = 0.05;
const PADDING: usize = 3;

fn fracture_params() -> FractureParams {
    FractureParams::new(TENSILE_STRENGTH, FRACTURE_ENERGY, BAND_WIDTH, YOUNGS).unwrap()
}

/// A bar along `x`, gripped on its two end layers and pulled apart at `PULL_SPEED`.
fn tension_bar(dx: f64) -> (FractureBody, f64) {
    tension_bar_with(dx, physis_mpm::TransferScheme::Apic, 0.1)
}

fn tension_bar_with(
    dx: f64,
    scheme: physis_mpm::TransferScheme,
    dt_scale: f64,
) -> (FractureBody, f64) {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let pad = PADDING as f64 * dx;
    let across = (WIDTH / dx).round() as usize;
    let cells = (LENGTH / dx).round() as usize;
    let geometry = Grid3D::new(
        -pad,
        -pad,
        -pad,
        LENGTH + pad,
        WIDTH + pad,
        WIDTH + pad,
        cells + 2 * PADDING,
        across + 2 * PADDING,
        across + 2 * PADDING,
    )
    .unwrap();
    let particles = block([0.0, 0.0, 0.0], [LENGTH, WIDTH, WIDTH], dx, DENSITY).unwrap();
    let dt = dt_scale * dx / material.dilatational_wave_speed();
    let mut config = FractureConfig::new(dt);
    config.scheme = scheme;
    config.grips = Some(Grips {
        low_x: dx,
        high_x: LENGTH - dx,
        left_velocity: -PULL_SPEED,
        right_velocity: PULL_SPEED,
    });
    let body = FractureBody::new(geometry, material, particles, fracture_params(), config);
    (body, WIDTH * WIDTH)
}

/// Everything a tension run measures, so both the acceptance test and the mesh
/// study report the same quantities.
struct TensionResult {
    peak_stress: f64,
    peak_time: f64,
    dissipated: f64,
    fracture_budget: f64,
    released: f64,
    stored_final: f64,
    max_speed: f64,
    max_creation: f64,
    damage_monotone: bool,
    steps: usize,
}

/// Runs a tension bar to `final_time`, tracking the peak stress, the dissipated
/// energy, the worst (most positive) energy-balance residual, and whether the
/// damage ever decreased.
fn run_tension(dx: f64, final_time: f64) -> TensionResult {
    let (mut body, area) = tension_bar(dx);
    let budget = FRACTURE_ENERGY * area;
    let initial = body.elastic_energy();
    let mut peak_stress = 0.0_f64;
    let mut peak_time = 0.0;
    let mut max_speed = 0.0_f64;
    let mut max_creation = f64::NEG_INFINITY;
    let mut damage_monotone = true;
    let mut previous = body.damage().to_vec();
    let dt = body.dt();
    let limit = ((final_time / dt).ceil() as usize).max(1);
    for _ in 0..limit {
        let report = body.step().unwrap();
        if report.mean_axial_stress > peak_stress {
            peak_stress = report.mean_axial_stress;
            peak_time = report.time;
        }
        max_speed = max_speed.max(report.max_speed);
        // Mechanical energy must never exceed what the grips supplied minus the
        // energy damage already removed: a positive residual would be creation.
        let creation = report.kinetic_energy + report.elastic_energy + report.gravitational_energy
            - initial
            - report.external_work
            + report.dissipated;
        max_creation = max_creation.max(creation);
        for (now, before) in body.damage().iter().zip(&previous) {
            if *now < before - 1e-15 {
                damage_monotone = false;
            }
        }
        previous.copy_from_slice(body.damage());
    }
    let report = body.report();
    TensionResult {
        peak_stress,
        peak_time,
        dissipated: report.dissipated,
        fracture_budget: budget,
        released: report.released,
        stored_final: report.elastic_energy,
        max_speed,
        max_creation,
        damage_monotone,
        steps: body.steps(),
    }
}

#[test]
fn damage_never_heals() {
    let params = fracture_params();
    let mut previous = 0.0;
    for i in 0..=2000 {
        let strain = i as f64 * 0.001;
        let damage = params.damage(strain);
        assert!(damage >= previous - 1e-15, "damage fell at strain {strain}");
        assert!((0.0..=1.0).contains(&damage));
        previous = damage;
    }
    assert_eq!(params.damage(0.0), 0.0);
    assert_eq!(params.damage(params.onset_strain()), 0.0);
    assert_eq!(params.damage(params.failure_strain()), 1.0);
}

#[test]
fn simulated_damage_never_decreases() {
    let result = run_tension(0.02, 0.15);
    assert!(
        result.damage_monotone,
        "a particle lost damage between steps (healing)"
    );
    assert!(result.dissipated > 0.0, "no damage ever formed");
}

#[test]
fn stretch_measures_ignore_rotation() {
    let angle: f64 = 0.7;
    let rotation = Mat3::from_rows([
        [angle.cos(), -angle.sin(), 0.0],
        [angle.sin(), angle.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ]);
    assert!((max_principal_stretch(&rotation) - 1.0).abs() < 1e-12);
    assert!(equivalent_tensile_strain(&rotation) < 1e-12);
    let stretch = Mat3::diag([1.2, 0.95, 0.95]);
    assert!((max_principal_stretch(&stretch) - 1.2).abs() < 1e-12);
    assert!((equivalent_tensile_strain(&stretch) - 0.2).abs() < 1e-12);
}

#[test]
fn tension_bar_fails_at_the_tensile_strength_and_fracture_energy() {
    let result = run_tension(0.02, 0.28);
    let stress_error = (result.peak_stress - TENSILE_STRENGTH) / TENSILE_STRENGTH;
    let energy_error = (result.dissipated - result.fracture_budget) / result.fracture_budget;
    println!(
        "tension dx=0.02: {} steps to t={:.3}s",
        result.steps, result.peak_time
    );
    println!(
        "  peak mean axial stress {:.3} Pa vs f_t {:.3} Pa ({:+.2}%)",
        result.peak_stress,
        TENSILE_STRENGTH,
        100.0 * stress_error
    );
    println!(
        "  dissipated {:.4e} J vs G_c*A {:.4e} J ({:+.2}%)",
        result.dissipated,
        result.fracture_budget,
        100.0 * energy_error
    );
    println!(
        "  released {:.4e} J, stored {:.4e} J, max speed {:.3} m/s, max creation residual {:+.2e} J",
        result.released, result.stored_final, result.max_speed, result.max_creation
    );
    assert!(
        stress_error.abs() < 0.05,
        "peak stress {:.3} Pa differs from f_t by {:.2}%",
        result.peak_stress,
        100.0 * stress_error.abs()
    );
    assert!(
        energy_error.abs() < 0.10,
        "dissipated {:.4e} J differs from G_c*A by {:.2}%",
        result.dissipated,
        100.0 * energy_error.abs()
    );
    // A physical model cannot release more elastic energy than the fracture
    // consumes plus what is still stored.
    assert!(
        result.released <= result.fracture_budget + result.stored_final + 1e-12,
        "released {:.4e} J exceeds G_c*A + stored {:.4e} J",
        result.released,
        result.fracture_budget + result.stored_final
    );
    // Energy is never created: the residual must never be meaningfully positive.
    assert!(
        result.max_creation <= 1e-5 * result.fracture_budget.max(1.0),
        "energy balance created {:.3e} J",
        result.max_creation
    );
}

#[test]
fn mesh_study_reports_the_drift() {
    // Same material (same G_c, same band width in metres) at two spacings.
    let coarse = run_tension(0.02, 0.22);
    let fine = run_tension(0.01, 0.22);
    let coarse_stress = coarse.peak_stress;
    let fine_stress = fine.peak_stress;
    let coarse_ratio = coarse.dissipated / coarse.fracture_budget;
    let fine_ratio = fine.dissipated / fine.fracture_budget;
    let stress_drift = (fine_stress - coarse_stress) / coarse_stress;
    let energy_drift = (fine.dissipated - coarse.dissipated) / coarse.dissipated;
    println!("mesh study of the same bar, same G_c = {FRACTURE_ENERGY} J/m², l_c = {BAND_WIDTH} m");
    println!(
        "  dx=0.020: peak {:.2} Pa, dissipated {:.3e} J (G_c*A ratio {:.3})",
        coarse_stress, coarse.dissipated, coarse_ratio
    );
    println!(
        "  dx=0.010: peak {:.2} Pa, dissipated {:.3e} J (G_c*A ratio {:.3})",
        fine_stress, fine.dissipated, fine_ratio
    );
    println!(
        "  drift (fine vs coarse): peak stress {:+.1}%, dissipated energy {:+.1}%",
        100.0 * stress_drift,
        100.0 * energy_drift
    );
    assert!(coarse_stress.is_finite() && fine_stress.is_finite());
    assert!(coarse.dissipated > 0.0 && fine.dissipated > 0.0);
}

#[test]
fn damaged_bar_stays_bounded_for_500_steps() {
    let (mut body, _) = tension_bar(0.02);
    let mut max_speed = 0.0_f64;
    let mut max_creation = f64::NEG_INFINITY;
    let initial = body.elastic_energy();
    for _ in 0..500 {
        let report = body.step().unwrap();
        max_speed = max_speed.max(report.max_speed);
        let creation = report.kinetic_energy + report.elastic_energy + report.gravitational_energy
            - initial
            - report.external_work
            + report.dissipated;
        max_creation = max_creation.max(creation);
    }
    let report = body.report();
    let wave = body.material().dilatational_wave_speed();
    println!(
        "stability: 500 steps, max |v| {max_speed:.3} m/s (dilatational wave speed {wave:.3} m/s), final mean damage {:.3}",
        report.mean_damage
    );
    assert!(
        max_speed.is_finite() && max_speed < 10.0 * wave,
        "damaged bar accelerated to {max_speed:.3} m/s"
    );
    assert!(
        max_creation <= 1e-5 * report.dissipated.max(1.0),
        "energy balance created {max_creation:.3e} J"
    );
}
