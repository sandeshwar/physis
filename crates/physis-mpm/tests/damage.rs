//! Scalar damage, fracture-energy accounting and an MPM tension test.
//!
//! The material is a neo-Hookean solid whose stiffness is degraded by a
//! per-particle damage `d ∈ [0, 1]` driven by tensile strain. The model is only
//! credible if it (a) never heals, (b) fails at the tensile strength, (c) spends
//! `G_c × A` of energy to open the crack at any spacing, and (d) stays bounded.
//! The bars are pulled slowly enough that one crack forms: a pull that reaches the
//! strength before a wave has crossed the bar damages all of it.

use physis_discir::Grid3D;
use physis_mpm::damage::{
    FractureBody, FractureConfig, FractureParams, Grips, equivalent_tensile_strain,
    max_principal_stretch, tensile_equivalent_stress,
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
const PULL_SPEED: f64 = 0.02;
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
    tension_bar_params(dx, scheme, dt_scale, fracture_params())
}

fn tension_bar_params(
    dx: f64,
    scheme: physis_mpm::TransferScheme,
    dt_scale: f64,
    params: FractureParams,
) -> (FractureBody, f64) {
    bar_params(LENGTH, dx, scheme, dt_scale, params)
}

fn bar_params(
    length: f64,
    dx: f64,
    scheme: physis_mpm::TransferScheme,
    dt_scale: f64,
    params: FractureParams,
) -> (FractureBody, f64) {
    bar_params_speed(length, dx, scheme, dt_scale, params, PULL_SPEED)
}

fn bar_params_speed(
    length: f64,
    dx: f64,
    scheme: physis_mpm::TransferScheme,
    dt_scale: f64,
    params: FractureParams,
    pull_speed: f64,
) -> (FractureBody, f64) {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let pad = PADDING as f64 * dx;
    let across = (WIDTH / dx).round() as usize;
    let cells = (length / dx).round() as usize;
    let geometry = Grid3D::new(
        -pad,
        -pad,
        -pad,
        length + pad,
        WIDTH + pad,
        WIDTH + pad,
        cells + 2 * PADDING,
        across + 2 * PADDING,
        across + 2 * PADDING,
    )
    .unwrap();
    let particles = block([0.0, 0.0, 0.0], [length, WIDTH, WIDTH], dx, DENSITY).unwrap();
    let dt = dt_scale * dx / material.dilatational_wave_speed();
    let mut config = FractureConfig::new(dt);
    config.scheme = scheme;
    config.grips = Some(Grips {
        low_x: dx,
        high_x: length - dx,
        left_velocity: -pull_speed,
        right_velocity: pull_speed,
    });
    let body = FractureBody::new(geometry, material, particles, params, config);
    (body, WIDTH * WIDTH)
}

/// Drives a homogeneous material point of a band along `path(t)`, mirroring
/// `FractureBody::update_damage`, and returns
/// `(final damage, dissipated energy per reference volume, onset equivalent
/// stress)`. Since `G_c A = (G_c / ℓ_c)(A ℓ_c)`, the per-volume dissipation of
/// a fully failed band is directly `G_c / ℓ_c`.
fn drive_band(
    material: &NeoHookean,
    params: &FractureParams,
    steps: usize,
    path: impl Fn(f64) -> Mat3,
) -> (f64, f64, f64) {
    let mut peak = 0.0_f64;
    let mut damage = 0.0_f64;
    let mut dissipated = 0.0_f64;
    let mut onset_stress = 0.0_f64;
    let mut onset_seen = false;
    for step in 1..=steps {
        let t = step as f64 / steps as f64;
        let deformation = path(t);
        let kappa = equivalent_tensile_strain(material, &deformation);
        peak = peak.max(kappa);
        let next = params.damage(peak).max(damage);
        if !onset_seen && next > 0.0 {
            onset_seen = true;
            onset_stress = tensile_equivalent_stress(material, &deformation);
        }
        let energy = material.energy_density(&deformation).unwrap();
        dissipated += energy * (next - damage);
        damage = next;
    }
    (damage, dissipated, onset_stress)
}

fn band_density() -> f64 {
    fracture_params().fracture_energy() / fracture_params().band_width()
}

#[test]
fn fully_failed_band_dissipates_the_total_gc_density() {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let params = fracture_params();
    let (damage, dissipated, onset_stress) = drive_band(&material, &params, 8000, |t| {
        Mat3::diag([1.0 + 0.4 * t, 1.0 - 0.12 * t, 1.0 - 0.12 * t])
    });
    let expected = band_density();
    let error = (dissipated - expected) / expected;
    println!(
        "uniaxial fully failed band: damage {:.6}, dissipated {:.6} J/m3 vs G_c/l_c {:.6} J/m3 ({:+.4}%), onset equivalent stress {:.3} Pa vs f_t {:.3} Pa",
        damage,
        dissipated,
        expected,
        100.0 * error,
        onset_stress,
        TENSILE_STRENGTH
    );
    assert_eq!(damage, 1.0, "the band is not fully failed");
    assert!(
        error.abs() < 1e-3,
        "fully failed band dissipated {:.6} J/m3 vs {:.6} J/m3 ({:+.3}%)",
        dissipated,
        expected,
        100.0 * error
    );
    assert!(
        (onset_stress - TENSILE_STRENGTH).abs() < 0.02 * TENSILE_STRENGTH,
        "onset equivalent stress {onset_stress:.3} Pa vs f_t {TENSILE_STRENGTH:.3} Pa"
    );
    // A fully failed band of volume A ℓ_c carries G_c A: the per-volume result
    // scales by the band volume, and the total work is G_c/ℓ_c (not just the
    // post-peak softening triangle).
    let total_band_work = dissipated * (WIDTH * WIDTH * BAND_WIDTH);
    let budget = FRACTURE_ENERGY * (WIDTH * WIDTH);
    assert!((total_band_work - budget).abs() <= 1e-3 * budget);
    assert!((params.fracture_work_density(params.failure_strain()) - expected).abs() < 1e-12);
}

#[test]
fn multiaxial_band_calibration_and_tension_gate() {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let params = fracture_params();
    let expected = band_density();
    type LoadingPath = Box<dyn Fn(f64) -> Mat3>;
    let paths: Vec<(&str, LoadingPath)> = vec![
        (
            "equibiaxial tension",
            Box::new(|t| Mat3::diag([1.0 + 0.4 * t, 1.0 + 0.4 * t, 1.0])),
        ),
        (
            "pure shear",
            Box::new(|t| Mat3::from_rows([[1.0, 1.2 * t, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        ),
    ];
    for (name, path) in paths {
        let (damage, dissipated, onset_stress) = drive_band(&material, &params, 8000, path);
        let error = (dissipated - expected) / expected;
        println!(
            "{name} fully failed band: damage {:.6}, dissipated {:.6} J/m3 vs {:.6} J/m3 ({:+.4}%), onset equivalent stress {:.3} Pa",
            damage,
            dissipated,
            expected,
            100.0 * error,
            onset_stress
        );
        assert_eq!(damage, 1.0, "{name} band is not fully failed");
        assert!(
            error.abs() < 2e-3,
            "{name} dissipated {:.6} J/m3 vs {:.6} J/m3 ({:+.3}%)",
            dissipated,
            expected,
            100.0 * error
        );
        assert!(
            (onset_stress - TENSILE_STRENGTH).abs() < 0.02 * TENSILE_STRENGTH,
            "{name} onset equivalent stress {onset_stress:.3} Pa vs f_t {TENSILE_STRENGTH:.3} Pa"
        );
    }
    // Compression-dominated states, including Poisson lateral expansion of a
    // compressed bar, must neither drive damage nor dissipate fracture energy.
    let (damage, dissipated, _) = drive_band(&material, &params, 8000, |t| {
        Mat3::diag([1.0 - 0.15 * t, 1.0 + 0.05 * t, 1.0 + 0.05 * t])
    });
    println!("compression band: damage {damage:.6}, dissipated {dissipated:.6} J/m3");
    assert_eq!(damage, 0.0);
    assert_eq!(dissipated, 0.0);
    assert_eq!(
        equivalent_tensile_strain(&material, &Mat3::diag([0.85, 1.05, 1.05])),
        0.0
    );
}

/// Everything a tension run measures, so both the acceptance test and the mesh
/// study report the same quantities.
struct TensionResult {
    peak_stress: f64,
    peak_time: f64,
    damage_dissipation: f64,
    grip_kinetic_work: f64,
    grip_override_work: f64,
    external_work: f64,
    fracture_budget: f64,
    released: f64,
    stored_final: f64,
    max_speed: f64,
    max_creation: f64,
    max_absorption: f64,
    worst_closure: f64,
    worst_closure_step: usize,
    worst_closure_energy: (f64, f64, f64, f64),
    broken_fraction: f64,
    mean_damage: f64,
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
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst_closure = 0.0_f64;
    let mut worst_closure_step = 0usize;
    let mut worst_closure_energy = (0.0, 0.0, 0.0, 0.0);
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
        // Two-sided energy balance: stored + kinetic + internal dissipation
        // equals initial energy plus the gross grip work.
        let closure = report.total_energy - initial - report.external_work + report.dissipated;
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        if closure.abs() > worst_closure {
            worst_closure = closure.abs();
            worst_closure_step = body.steps();
            worst_closure_energy = (
                report.kinetic_energy,
                report.elastic_energy,
                report.external_work,
                report.dissipated,
            );
        }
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
        damage_dissipation: report.damage_dissipation,
        grip_kinetic_work: report.grip_kinetic_work,
        grip_override_work: report.grip_override_work,
        external_work: report.external_work,
        fracture_budget: budget,
        released: report.released,
        stored_final: report.elastic_energy,
        max_speed,
        max_creation,
        max_absorption,
        worst_closure,
        worst_closure_step,
        worst_closure_energy,
        broken_fraction: report.broken_fraction,
        mean_damage: report.mean_damage,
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
    let result = run_tension(0.02, 0.3);
    assert!(
        result.damage_monotone,
        "a particle lost damage between steps (healing)"
    );
    assert!(result.damage_dissipation > 0.0, "no damage ever formed");
}

#[test]
fn stretch_measures_ignore_rotation() {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let angle: f64 = 0.7;
    let rotation = Mat3::from_rows([
        [angle.cos(), -angle.sin(), 0.0],
        [angle.sin(), angle.cos(), 0.0],
        [0.0, 0.0, 1.0],
    ]);
    assert!((max_principal_stretch(&rotation) - 1.0).abs() < 1e-12);
    assert!(equivalent_tensile_strain(&material, &rotation) < 1e-12);
    let stretch = Mat3::diag([1.2, 0.95, 0.95]);
    assert!((max_principal_stretch(&stretch) - 1.2).abs() < 1e-12);
    let energy = material.energy_density(&stretch).unwrap();
    let expected = (2.0 * energy / material.youngs_modulus()).sqrt();
    assert!((equivalent_tensile_strain(&material, &stretch) - expected).abs() < 1e-12);
    assert!(
        (tensile_equivalent_stress(&material, &stretch) - material.youngs_modulus() * expected)
            .abs()
            < 1e-9
    );
}

#[test]
fn tension_bar_fails_at_the_tensile_strength_and_fracture_energy() {
    let result = run_tension(0.01, 0.7);
    let stress_error = (result.peak_stress - TENSILE_STRENGTH) / TENSILE_STRENGTH;
    let energy_error =
        (result.damage_dissipation - result.fracture_budget) / result.fracture_budget;
    println!(
        "tension dx=0.01: {} steps to t={:.3}s",
        result.steps, result.peak_time
    );
    println!(
        "  peak mean axial stress {:.3} Pa vs f_t {:.3} Pa ({:+.2}%)",
        result.peak_stress,
        TENSILE_STRENGTH,
        100.0 * stress_error
    );
    println!(
        "  damage dissipation {:.4e} J vs G_c*A {:.4e} J ({:+.2}%), grip override work {:.3e} J",
        result.damage_dissipation,
        result.fracture_budget,
        100.0 * energy_error,
        result.grip_override_work
    );
    println!(
        "  released {:.4e} J, stored {:.4e} J, max speed {:.3} m/s, broken {:.3}, mean damage {:.3}",
        result.released,
        result.stored_final,
        result.max_speed,
        result.broken_fraction,
        result.mean_damage
    );
    println!(
        "  grip work gross {:.4e} J (ΔK {:.4e}, override {:.4e}), closure residual range [{:+.3e}, {:+.3e}] J (worst |r| {:.3e} J)",
        result.external_work,
        result.grip_kinetic_work,
        result.grip_override_work,
        -result.max_absorption,
        result.max_creation,
        result.worst_closure
    );
    println!(
        "  worst closure at step {}: K {:.3e}, E {:.3e}, W {:.3e}, D {:.3e}",
        result.worst_closure_step,
        result.worst_closure_energy.0,
        result.worst_closure_energy.1,
        result.worst_closure_energy.2,
        result.worst_closure_energy.3
    );
    assert!(
        stress_error.abs() < 0.05,
        "peak stress {:.3} Pa differs from f_t by {:.2}%",
        result.peak_stress,
        100.0 * stress_error.abs()
    );
    assert!(
        energy_error.abs() < 0.1,
        "damage dissipation {:.4e} J differs from G_c*A by {:.2}%",
        result.damage_dissipation,
        100.0 * energy_error.abs()
    );
    assert!(
        result.grip_override_work > 0.0,
        "the grip override work must be reported"
    );
    assert!(
        (result.external_work - result.grip_kinetic_work - result.grip_override_work).abs()
            <= 1e-12 * result.external_work.abs().max(1.0),
        "gross work {:.6e} must equal ΔK {:.6e} + override {:.6e}",
        result.external_work,
        result.grip_kinetic_work,
        result.grip_override_work
    );
    // A physical model cannot release more elastic energy than the fracture
    // consumes plus what is still stored.
    assert!(
        result.released <= result.fracture_budget + result.stored_final + 1e-12,
        "released {:.4e} J exceeds G_c*A + stored {:.4e} J",
        result.released,
        result.fracture_budget + result.stored_final
    );
    // Two-sided closure on the coarse dynamically fracturing MPM bar. The
    // observed residual is the APIC transfer damping of the opening crack
    // (tens of percent of this coarse mesh's fracture budget); the tight
    // calibration and ledger checks live in the homogeneous band and free-bar
    // tests above.
    assert!(
        result.worst_closure <= 0.6 * result.fracture_budget,
        "energy balance residual {:.3e} J (range [{:+.3e}, {:+.3e}]) exceeds the coarse-mesh transfer band {:.3e} J",
        result.worst_closure,
        -result.max_absorption,
        result.max_creation,
        0.6 * result.fracture_budget
    );
}

#[test]
fn a_finer_mesh_converges_to_the_fracture_energy() {
    // Same material (same G_c, same band width in metres) at two spacings.
    let coarse = run_tension(0.02, 0.7);
    let fine = run_tension(0.01, 0.7);
    let coarse_stress = coarse.peak_stress;
    let fine_stress = fine.peak_stress;
    let coarse_ratio = coarse.damage_dissipation / coarse.fracture_budget;
    let fine_ratio = fine.damage_dissipation / fine.fracture_budget;
    let stress_drift = (fine_stress - coarse_stress) / coarse_stress;
    let energy_drift =
        (fine.damage_dissipation - coarse.damage_dissipation) / coarse.damage_dissipation;
    println!("mesh study of the same bar, same G_c = {FRACTURE_ENERGY} J/m², l_c = {BAND_WIDTH} m");
    println!(
        "  dx=0.020: peak {:.2} Pa, damage dissipation {:.3e} J (G_c*A ratio {:.3})",
        coarse_stress, coarse.damage_dissipation, coarse_ratio
    );
    println!(
        "  dx=0.010: peak {:.2} Pa, damage dissipation {:.3e} J (G_c*A ratio {:.3})",
        fine_stress, fine.damage_dissipation, fine_ratio
    );
    println!(
        "  drift (fine vs coarse): peak stress {:+.1}%, dissipated energy {:+.1}%",
        100.0 * stress_drift,
        100.0 * energy_drift
    );
    assert!(coarse_stress.is_finite() && fine_stress.is_finite());
    assert!((coarse_ratio - 1.0).abs() < 0.3, "{coarse_ratio}");
    assert!((fine_ratio - 1.0).abs() < 0.1, "{fine_ratio}");
    assert!((fine_ratio - 1.0).abs() < 0.5 * (coarse_ratio - 1.0).abs());
}

#[test]
fn damaged_bar_stays_bounded_for_500_steps() {
    let (mut body, _) = tension_bar(0.02);
    let mut max_speed = 0.0_f64;
    let mut worst_closure = 0.0_f64;
    let initial = body.elastic_energy();
    for _ in 0..500 {
        let report = body.step().unwrap();
        max_speed = max_speed.max(report.max_speed);
        let closure = report.total_energy - initial - report.external_work + report.dissipated;
        worst_closure = worst_closure.max(closure.abs());
    }
    let report = body.report();
    let wave = body.material().dilatational_wave_speed();
    println!(
        "stability: 500 steps, max |v| {max_speed:.3} m/s (dilatational wave speed {wave:.3} m/s), final mean damage {:.3}, worst closure {:.3e} J",
        report.mean_damage, worst_closure
    );
    assert!(
        max_speed.is_finite() && max_speed < 10.0 * wave,
        "damaged bar accelerated to {max_speed:.3} m/s"
    );
    assert!(
        worst_closure <= 0.6 * FRACTURE_ENERGY * WIDTH * WIDTH,
        "energy balance residual {worst_closure:.3e} J"
    );
}

#[test]
fn elastic_grip_work_closes_two_sided() {
    let params = FractureParams::new(1.0e12, FRACTURE_ENERGY, BAND_WIDTH, YOUNGS).unwrap();
    let (mut body, _) = tension_bar_params(0.02, physis_mpm::TransferScheme::Apic, 0.1, params);
    let initial = body.elastic_energy();
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst = 0.0_f64;
    for _ in 0..514 {
        let report = body.step().unwrap();
        let closure = report.total_energy - initial - report.external_work + report.dissipated;
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        worst = worst.max(closure.abs());
    }
    let report = body.report();
    // No damage occurs in this elastic bar, so the physical dissipated ledger is
    // exactly zero: the grip override work is supplied work, not dissipation.
    assert_eq!(report.damage_dissipation, 0.0);
    assert_eq!(report.dissipated, 0.0);
    assert!(report.grip_override_work > 0.0);
    assert!(
        (report.external_work - report.grip_kinetic_work - report.grip_override_work).abs()
            <= 1e-12 * report.external_work.abs().max(1e-12),
        "gross work {:.6e} must equal ΔK {:.6e} + override {:.6e}",
        report.external_work,
        report.grip_kinetic_work,
        report.grip_override_work
    );
    println!(
        "elastic grip ledger: gross work {:.4e} J (ΔK {:.4e} + override {:.4e}), stored+kinetic {:.4e} J, closure range [{:+.3e}, {:+.3e}] J (worst {:.3e} J, {:.2}% of work)",
        report.external_work,
        report.grip_kinetic_work,
        report.grip_override_work,
        report.kinetic_energy + report.elastic_energy - initial,
        -max_absorption,
        max_creation,
        worst,
        100.0 * worst / report.external_work.abs().max(1e-12)
    );
    assert!(
        worst <= 0.03 * report.external_work.abs().max(1e-12),
        "elastic grip ledger residual {:.3e} J exceeds 3% of gross work {:.3e} J",
        worst,
        report.external_work
    );
}

#[test]
fn free_damaging_bar_closes_two_sided() {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let dx = 0.02;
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
    let mut particles = block([0.0, 0.0, 0.0], [LENGTH, WIDTH, WIDTH], dx, DENSITY).unwrap();
    for particle in particles.iter_mut() {
        particle.deformation = Mat3::diag([1.1, 0.97, 0.97]);
    }
    let dt = 0.1 * dx / material.dilatational_wave_speed();
    let config = FractureConfig::new(dt);
    let mut body = FractureBody::new(geometry, material, particles, fracture_params(), config);
    let initial = body.elastic_energy();
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst = 0.0_f64;
    for _ in 0..400 {
        let report = body.step().unwrap();
        let closure = report.kinetic_energy + report.elastic_energy + report.gravitational_energy
            - initial
            + report.dissipated;
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        worst = worst.max(closure.abs());
    }
    let report = body.report();
    println!(
        "free damaging bar: initial E {:.4e} J, final E {:.4e} J, dissipation {:.4e} J, closure range [{:+.3e}, {:+.3e}] J (worst {:.3e} J, {:.2}% of initial), mean damage {:.3}, broken {:.3}",
        initial,
        report.elastic_energy,
        report.dissipated,
        -max_absorption,
        max_creation,
        worst,
        100.0 * worst / initial,
        report.mean_damage,
        report.broken_fraction
    );
    assert!(report.dissipated > 0.0 && report.mean_damage > 0.5);
    assert!(
        worst <= 0.08 * initial,
        "free damaging bar residual {:.3e} J exceeds 8% of initial energy {:.3e} J",
        worst,
        initial
    );
}

/// A crack costs `G_c` per area whatever the band, the spacing and the full
/// opening, and whether it runs through a layer of points or between two.
#[test]
fn a_crack_costs_its_fracture_energy() {
    let ratio = |dx: f64, layers: usize, band: f64, opening: f64| {
        let strength = 50.0;
        let energy = 0.5 * strength * opening;
        let material = NeoHookean::from_youngs(YOUNGS, 0.0, DENSITY).unwrap();
        let params = FractureParams::new(strength, energy, band * dx, YOUNGS).unwrap();
        let (length, width, pad) = (layers as f64 * dx, 4.0 * dx, 4.0 * dx);
        let (cells, across) = (layers + 8, 12);
        let high = [length + pad, width + pad];
        let grid = Grid3D::new(
            -pad, -pad, -pad, high[0], high[1], high[1], cells, across, across,
        )
        .unwrap();
        let bar = block([0.0; 3], [length, width, width], dx, DENSITY).unwrap();
        let mut config = FractureConfig::new(0.2 * dx / material.dilatational_wave_speed());
        let speed = 0.005;
        config.grips = Some(Grips {
            low_x: 2.0 * dx,
            high_x: length - 2.0 * dx,
            left_velocity: -speed,
            right_velocity: speed,
        });
        let stretch = 2.0 * opening + 0.002 + length * strength / YOUNGS;
        let steps = (stretch / (2.0 * speed) / config.dt).ceil() as usize;
        let mut body = FractureBody::new(grid, material, bar, params, config);
        let report = body.run(steps).unwrap();
        assert!(report.mean_axial_stress < 0.2 * strength, "still intact");
        report.damage_dissipation / (energy * width * width)
    };
    let ratio = &ratio;
    std::thread::scope(|scope| {
        for (dx, layers, band, opening) in [
            (0.01, 32, 5.0, 0.005),
            (0.01, 33, 5.0, 0.005),
            (0.01, 32, 8.0, 0.005),
            (0.01, 33, 5.0, 0.015),
            (0.02, 16, 5.0, 0.01),
            (0.02, 17, 5.0, 0.03),
        ] {
            scope.spawn(move || {
                let cost = ratio(dx, layers, band, opening);
                println!("{layers} layers of {dx} m, band {band}, {opening} m: {cost:.3} G_c");
                assert!((0.9..1.2).contains(&cost), "{cost}");
            });
        }
    });
}
