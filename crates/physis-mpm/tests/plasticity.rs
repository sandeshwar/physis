//! J2 plasticity validation: yield at σ_y, residual plastic strain on unloading,
//! and an energy ledger that never creates energy.
//!
//! The first test drives a homogeneous material point along a uniaxial
//! stress-free-lateral path. The second pulls an MPM bar with displacement
//! grips and checks the same yield plateau plus the full mechanical ledger
//! `K + ψ(F_e) + D_p + V_g = W_ext`.

use physis_discir::Grid3D;
use physis_mpm::damage::Grips;
use physis_mpm::plasticity::{J2Plasticity, PlasticState, PlasticUpdate, PlasticityError};
use physis_mpm::{Mat3, PlasticBody, PlasticConfig, block};

const YOUNGS: f64 = 1.0e5;
const POISSON: f64 = 0.3;
const DENSITY: f64 = 1000.0;
const YIELD_STRESS: f64 = 1000.0;
const HARDENING: f64 = 50.0;

fn material() -> J2Plasticity {
    J2Plasticity::from_youngs(YOUNGS, POISSON, DENSITY, YIELD_STRESS, HARDENING).unwrap()
}

/// Finds the lateral stretch giving zero lateral Kirchhoff stress at `axial`.
fn uniaxial_state(
    material: &J2Plasticity,
    state: &PlasticState,
    axial: f64,
) -> (PlasticState, PlasticUpdate, Mat3) {
    let mut low = 0.5_f64;
    let mut high = 1.5_f64;
    let mut best = (
        *state,
        material
            .return_map(&mut state.clone(), &Mat3::IDENTITY)
            .unwrap(),
        Mat3::IDENTITY,
    );
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        let deformation = Mat3::diag([axial, middle, middle]);
        let mut trial = *state;
        let update = material.return_map(&mut trial, &deformation).unwrap();
        if update.stress.rows[1][1] > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
        best = (trial, update, deformation);
    }
    best
}

/// Finds the axial stretch giving zero axial Kirchhoff stress for a fixed state.
fn zero_stress_stretch(
    material: &J2Plasticity,
    state: &PlasticState,
    low: f64,
    high: f64,
) -> (f64, PlasticState, PlasticUpdate, Mat3) {
    let mut low = low;
    let mut high = high;
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        let (_, update, _) = uniaxial_state(material, state, middle);
        if update.stress.rows[0][0] > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
    }
    let axial = 0.5 * (low + high);
    let (next, update, deformation) = uniaxial_state(material, state, axial);
    (axial, next, update, deformation)
}

fn stored_energy(material: &J2Plasticity, state: &PlasticState, deformation: &Mat3) -> f64 {
    material.stored_energy_density(state, deformation).unwrap()
}

#[test]
fn uniaxial_tension_yields_at_sigma_y_and_unloads_to_the_plastic_strain() {
    let material = material();
    let mut state = PlasticState::virgin();
    let mut deformation = uniaxial_tensor(1.0, 1.0);
    let mut previous_stress = Mat3::ZERO;
    let mut first_yield: Option<(f64, f64)> = None;
    let mut dissipated = 0.0_f64;
    let mut external_work = 0.0_f64;
    let mut initial_energy = 0.0_f64;
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst_closure = 0.0_f64;

    let steps = 300;
    let peak_stretch = 1.03;
    for step in 1..=steps {
        let axial = 1.0 + (peak_stretch - 1.0) * step as f64 / steps as f64;
        let (next, update, next_deformation) = uniaxial_state(&material, &state, axial);
        let stress = update.stress;
        let current_nominal = stress * next_deformation.inverse().unwrap().transpose();
        let previous_nominal = previous_stress * deformation.inverse().unwrap().transpose();
        let delta = next_deformation - deformation;
        external_work += 0.5
            * (previous_nominal.rows[0][0] + current_nominal.rows[0][0])
            * delta.rows[0][0]
            + 0.5 * (previous_nominal.rows[1][1] + current_nominal.rows[1][1]) * delta.rows[1][1]
            + 0.5 * (previous_nominal.rows[2][2] + current_nominal.rows[2][2]) * delta.rows[2][2];
        dissipated += update.plastic_dissipation;
        if update.yielded && first_yield.is_none() {
            first_yield = Some((stress.rows[0][0], update.delta_alpha));
        }
        let energy = stored_energy(&material, &next, &next_deformation);
        let creation = external_work - (energy - initial_energy) - dissipated;
        max_creation = max_creation.max(creation);
        max_absorption = max_absorption.max(-creation);
        worst_closure = worst_closure.max(creation.abs());
        if step == 1 {
            initial_energy = 0.0;
        }
        state = next;
        deformation = next_deformation;
        previous_stress = stress;
    }

    let (yield_axial, _) = first_yield.expect("the bar never yielded");
    let yield_error = (yield_axial - YIELD_STRESS).abs() / YIELD_STRESS;
    println!(
        "uniaxial tension: first yield at axial stress {yield_axial:.3} Pa vs sigma_y {YIELD_STRESS:.3} Pa ({:+.3}%)",
        100.0 * (yield_axial - YIELD_STRESS) / YIELD_STRESS
    );
    assert!(
        yield_error < 0.02,
        "yield stress {yield_axial:.3} Pa differs from {YIELD_STRESS:.3} Pa by {:.2}%",
        100.0 * yield_error
    );
    assert!(
        worst_closure <= 1e-5 * dissipated.max(1e-12),
        "material-point ledger residual {worst_closure:.3e} J/m3 (range [{:+.3e}, {:+.3e}])",
        -max_absorption,
        max_creation
    );

    let alpha = state.equivalent_plastic_strain;
    let plastic_stretch = state.plastic_deformation.rows[0][0];
    assert!(
        (state.plastic_deformation.determinant() - 1.0).abs() < 1e-10,
        "plastic deformation is not incompressible: J_p = {}",
        state.plastic_deformation.determinant()
    );
    assert!(
        (plastic_stretch - alpha.exp()).abs() < 1e-9 * alpha.exp(),
        "F_p_xx {plastic_stretch:.8} vs exp(alpha) {:.8}",
        alpha.exp()
    );

    // Unload elastically to zero axial stress and measure the residual strain.
    let (residual_stretch, _, _, residual_deformation) =
        zero_stress_stretch(&material, &state, 1.0, peak_stretch);
    let residual_strain = residual_stretch - 1.0;
    let expected_strain = alpha.exp() - 1.0;
    let unloading_error = (residual_strain - expected_strain).abs() / expected_strain;
    // The small-strain estimate sigma_y / E = 1 % gives about 2 % plastic strain.
    let analytic_strain = (peak_stretch - 1.0) - YIELD_STRESS / YOUNGS;
    let analytic_error = (residual_strain - analytic_strain).abs() / analytic_strain;
    println!(
        "unloading: residual strain {residual_strain:.6} vs exp(alpha)-1 {expected_strain:.6} ({:+.3}%) and analytic {analytic_strain:.6} ({:+.3}%)",
        100.0 * (residual_strain - expected_strain) / expected_strain,
        100.0 * (residual_strain - analytic_strain) / analytic_strain
    );
    println!(
        "material-point ledger: work {external_work:.6e}, stored {:.6e}, dissipated {:.6e} J/m3, max creation {:+.2e}",
        stored_energy(&material, &state, &residual_deformation),
        dissipated,
        max_creation
    );
    assert!(
        unloading_error < 0.02,
        "residual strain {residual_strain:.6} differs from expected {expected_strain:.6} by {:.2}%",
        100.0 * unloading_error
    );
    assert!(
        analytic_error < 0.02,
        "residual strain {residual_strain:.6} differs from analytic {analytic_strain:.6} by {:.2}%",
        100.0 * analytic_error
    );
}

fn uniaxial_tensor(axial: f64, lateral: f64) -> Mat3 {
    Mat3::diag([axial, lateral, lateral])
}

const LENGTH: f64 = 0.2;
const WIDTH: f64 = 0.06;
const PULL_SPEED: f64 = 0.02;
const PADDING: usize = 3;
const DX: f64 = 0.02;

fn tension_bar() -> (PlasticBody, f64) {
    let material = material();
    let pad = PADDING as f64 * DX;
    let across = (WIDTH / DX) as usize;
    let cells = (LENGTH / DX) as usize;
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
    let particles = block([0.0, 0.0, 0.0], [LENGTH, WIDTH, WIDTH], DX, DENSITY).unwrap();
    let dt = 0.1 * DX / material.elastic().dilatational_wave_speed();
    let mut config = PlasticConfig::new(dt);
    config.grips = Some(Grips {
        low_x: DX,
        high_x: LENGTH - DX,
        left_velocity: -PULL_SPEED,
        right_velocity: PULL_SPEED,
    });
    (
        PlasticBody::new(geometry, material, particles, config),
        WIDTH * WIDTH,
    )
}

fn creation_residual(body: &PlasticBody, initial: f64) -> f64 {
    let report = body.report();
    report.kinetic_energy + report.elastic_energy + report.gravitational_energy
        - initial
        - report.external_work
        + report.dissipated
}

#[test]
fn plastic_bar_yields_near_sigma_y_and_never_creates_energy() {
    let (mut body, _) = tension_bar();
    let initial = body.elastic_energy();
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst_closure = 0.0_f64;
    let mut max_speed = 0.0_f64;
    let mut peak_axial = 0.0_f64;
    let mut peak_equivalent = 0.0_f64;
    // Pull to about 3 % nominal strain, then unload by reversing the grips.
    let load_time = 0.15;
    let unload_time = 0.05;
    let dt = body.dt();
    let load_steps = (load_time / dt).ceil() as usize;
    let unload_steps = (unload_time / dt).ceil() as usize;
    for _ in 0..load_steps {
        let report = body.step().unwrap();
        let closure = creation_residual(&body, initial);
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        worst_closure = worst_closure.max(closure.abs());
        max_speed = max_speed.max(report.max_speed);
        peak_axial = peak_axial.max(report.mean_axial_stress);
        peak_equivalent = peak_equivalent.max(report.mean_equivalent_stress);
    }
    let loaded_alpha = body
        .states()
        .iter()
        .map(|state| state.equivalent_plastic_strain)
        .fold(0.0_f64, f64::max);
    // Reverse the grips to unload the elastic strain.
    if let Some(grips) = body.config().grips {
        let mut reversed = grips;
        reversed.left_velocity = -reversed.left_velocity;
        reversed.right_velocity = -reversed.right_velocity;
        body.config_mut().grips = Some(reversed);
    }
    let mut residual_stress = f64::INFINITY;
    for _ in 0..unload_steps {
        let report = body.step().unwrap();
        let closure = creation_residual(&body, initial);
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        worst_closure = worst_closure.max(closure.abs());
        max_speed = max_speed.max(report.max_speed);
        residual_stress = report.mean_axial_stress;
        if residual_stress <= 0.0 {
            break;
        }
    }
    let report = body.report();
    // Compare the residual axial total strain in the gauge with the accumulated
    // equivalent plastic strain; with the grips released to zero mean stress
    // the elastic part is small and log(F_xx) should track alpha.
    let mut gauge_log_fxx = 0.0_f64;
    let mut gauge_alpha = 0.0_f64;
    let mut gauge_count = 0_usize;
    for (particle, state) in body.particles().iter().zip(body.states()) {
        if particle.position[0] > 0.06 && particle.position[0] < 0.14 {
            gauge_log_fxx += particle.deformation.rows[0][0].ln();
            gauge_alpha += state.equivalent_plastic_strain;
            gauge_count += 1;
        }
    }
    if gauge_count > 0 {
        gauge_log_fxx /= gauge_count as f64;
        gauge_alpha /= gauge_count as f64;
    }
    let tolerance = 2e-2 * report.dissipated.max(1e-12);
    println!(
        "plastic bar: peak mean axial {peak_axial:.2} Pa, peak equivalent {peak_equivalent:.2} Pa vs sigma_y {YIELD_STRESS:.2} Pa"
    );
    println!(
        "  max alpha {loaded_alpha:.4e}, dissipated {:.4e} J, gross external work {:.4e} J (ΔK {:.4e} + override {:.4e})",
        report.dissipated,
        report.external_work,
        report.grip_kinetic_work,
        report.grip_override_work
    );
    println!(
        "  closure residual range [{:+.3e}, {:+.3e}] J, worst |r| {:.3e} J (tolerance {:.1e}), max speed {:.3} m/s",
        -max_absorption, max_creation, worst_closure, tolerance, max_speed
    );
    let residual_error = (gauge_log_fxx - gauge_alpha).abs() / gauge_alpha.max(1e-30);
    println!(
        "  after unloading: mean axial stress {residual_stress:+.2} Pa, gauge log(F_xx) {gauge_log_fxx:.5} vs alpha {gauge_alpha:.5} ({:+.2}%)",
        100.0 * (gauge_log_fxx - gauge_alpha) / gauge_alpha.max(1e-30)
    );
    assert!(
        loaded_alpha > 0.005,
        "the bar never yielded: max alpha {loaded_alpha:.3e}"
    );
    assert!(
        peak_equivalent > 0.8 * YIELD_STRESS,
        "bar stress {peak_equivalent:.1} Pa never reached sigma_y {YIELD_STRESS:.1} Pa"
    );
    assert!(
        worst_closure <= tolerance,
        "plastic bar ledger residual {worst_closure:.3e} J (range [{:+.3e}, {:+.3e}])",
        -max_absorption,
        max_creation
    );
    assert!(
        max_speed.is_finite()
            && max_speed < 10.0 * body.material().elastic().dilatational_wave_speed(),
        "bar accelerated to {max_speed:.2} m/s"
    );
    assert!(
        residual_error < 0.10,
        "unloaded gauge log(F_xx) {gauge_log_fxx:.5} differs from plastic strain {gauge_alpha:.5} by {:.1}%",
        100.0 * residual_error
    );
}

#[test]
fn rejects_invalid_parameters() {
    let elastic = physis_mpm::NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    assert_eq!(
        J2Plasticity::new(elastic, -1.0, 0.0),
        Err(PlasticityError::NonPositiveYieldStress)
    );
}
