//! Combined J2 plasticity and scalar damage validation.
//!
//! The combined material must reduce to the separate models in the two limits,
//! degrade the stress in between, and keep one shared energy ledger:
//!
//! - with damage switched off (a very large tensile strength) it reproduces
//!   [`J2Plasticity::return_map`] exactly;
//! - with plasticity switched off (a very large yield stress) it reproduces
//!   the [`FractureParams`] damage law and its elastic energy release;
//! - with both acting, the degraded stress never exceeds the softened yield
//!   surface, the yield surface shrinks as damage grows, the damage never
//!   heals, and the work supplied is accounted for by the stored energy plus
//!   the sum of the plastic and damage dissipation.

use physis_discir::Grid3D;
use physis_mpm::damage::{FractureParams, Grips, equivalent_tensile_strain};
use physis_mpm::plastic_damage::{PlasticDamage, PlasticDamageBody, PlasticDamageState};
use physis_mpm::plasticity::{J2Plasticity, PlasticState};
use physis_mpm::{Mat3, NeoHookean, PlasticConfig, block};

const YOUNGS: f64 = 1.0e5;
const POISSON: f64 = 0.3;
const DENSITY: f64 = 1000.0;
const YIELD_STRESS: f64 = 1000.0;
const HARDENING: f64 = 50.0;

fn plastic() -> J2Plasticity {
    J2Plasticity::from_youngs(YOUNGS, POISSON, DENSITY, YIELD_STRESS, HARDENING).unwrap()
}

fn fracture(tensile_strength: f64, youngs: f64) -> FractureParams {
    FractureParams::new(tensile_strength, 1.6, 0.05, youngs).unwrap()
}

/// Diagonally stretched deformation, `F = diag(1 + ε, 1 − ν ε, 1 − ν ε)`.
fn stretch(axial: f64) -> Mat3 {
    let lateral = 1.0 - POISSON * (axial - 1.0);
    Mat3::diag([axial, lateral, lateral])
}

fn equivalent(stress: &Mat3) -> f64 {
    let mean = stress.trace() / 3.0;
    let deviator = *stress - Mat3::IDENTITY.scale(mean);
    (1.5 * deviator.frobenius_squared()).sqrt()
}

#[test]
fn damage_off_reproduces_the_j2_plastic_model() {
    // A tensile strength far beyond any stress on the path keeps d = 0.
    let plastic = plastic();
    let combined = PlasticDamage::new(plastic, fracture(1.0e12, YOUNGS));
    let mut combined_state = PlasticState::virgin();
    let mut combined_damage = PlasticDamageState::virgin();
    let mut reference_state = PlasticState::virgin();
    let mut yielded = false;
    for step in 1..=120 {
        let deformation = stretch(1.0 + 0.05 * step as f64 / 120.0);
        let update = combined
            .update(&mut combined_state, &mut combined_damage, &deformation)
            .unwrap();
        let reference = plastic
            .return_map(&mut reference_state, &deformation)
            .unwrap();
        yielded |= reference.yielded;
        for (left, right) in update.stress.rows.iter().zip(reference.stress.rows) {
            for (value, expected) in left.iter().zip(right) {
                assert!(
                    (value - expected).abs() < 1e-9 * 1.0e3,
                    "stress {value} differs from the plastic limit {expected}"
                );
            }
        }
        assert!(
            (combined_state.equivalent_plastic_strain - reference_state.equivalent_plastic_strain)
                .abs()
                < 1e-12
        );
        assert_eq!(update.damage, 0.0);
        assert_eq!(update.damage_dissipation, 0.0);
        assert!(
            (update.plastic_dissipation - reference.plastic_dissipation).abs()
                < 1e-12 * reference.plastic_dissipation.max(1.0),
            "plastic dissipation {} vs {}",
            update.plastic_dissipation,
            reference.plastic_dissipation
        );
    }
    assert!(yielded, "the path must yield in the plastic limit");
}

#[test]
fn plasticity_off_reproduces_the_scalar_damage_model() {
    // A yield stress far beyond any stress on the path keeps the plastic flow
    // at zero, leaving the damage-only limit.
    let youngs = 1.0e4;
    let elastic = NeoHookean::from_youngs(youngs, POISSON, DENSITY).unwrap();
    let plastic = J2Plasticity::new(elastic, 1.0e12, 0.0).unwrap();
    let params = fracture(200.0, youngs);
    let combined = PlasticDamage::new(plastic, params);
    let mut state = PlasticState::virgin();
    let mut damage = PlasticDamageState::virgin();
    let mut peak = 0.0_f64;
    let mut previous_damage = 0.0_f64;
    let mut damage_dissipation = 0.0_f64;
    for step in 1..=200 {
        let deformation = stretch(1.0 + 0.12 * step as f64 / 200.0);
        let update = combined
            .update(&mut state, &mut damage, &deformation)
            .unwrap();
        assert!(!update.yielded);
        assert_eq!(update.delta_alpha, 0.0);
        assert_eq!(update.plastic_dissipation, 0.0);
        let strain = equivalent_tensile_strain(&elastic, &deformation);
        peak = peak.max(strain);
        let expected_damage = params.damage(peak);
        assert!(
            (update.damage - expected_damage).abs() < 1e-14,
            "damage {} vs {}",
            update.damage,
            expected_damage
        );
        let undamaged = elastic.kirchhoff_stress(&deformation).unwrap();
        let expected_stress = undamaged.scale(1.0 - expected_damage);
        for (left, right) in update.stress.rows.iter().zip(expected_stress.rows) {
            for (value, expected) in left.iter().zip(right) {
                assert!(
                    (value - expected).abs() < 1e-9,
                    "stress {value} vs damage-only {expected}"
                );
            }
        }
        let energy = elastic.energy_density(&deformation).unwrap();
        damage_dissipation += energy * (expected_damage - previous_damage);
        assert!(
            (update.damage_dissipation - energy * (expected_damage - previous_damage)).abs()
                < 1e-12,
            "damage dissipation mismatch"
        );
        previous_damage = expected_damage;
    }
    assert!(
        previous_damage > 0.5,
        "the path must damage in the damage limit: d = {previous_damage}"
    );
    assert_eq!(damage.damage, previous_damage);
    assert!(damage_dissipation > 0.0);
}

#[test]
fn combined_model_degrades_stress_and_keeps_one_ledger() {
    let youngs = 1.0e4;
    let elastic = NeoHookean::from_youngs(youngs, POISSON, DENSITY).unwrap();
    let plastic = J2Plasticity::new(elastic, YIELD_STRESS, HARDENING).unwrap();
    let combined = PlasticDamage::new(plastic, fracture(200.0, youngs));
    let mut state = PlasticState::virgin();
    let mut damage = PlasticDamageState::virgin();

    let steps = 24000;
    let peak_stretch = 1.12;
    let mut deformation = stretch(1.0);
    let mut previous_stress = combined.stress(&state, &damage, &deformation).unwrap();
    let mut external_work = 0.0_f64;
    let mut dissipated = 0.0_f64;
    let mut saw_yield = false;
    let mut saw_damage = false;
    let mut previous_damage = 0.0_f64;
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst_closure = 0.0_f64;

    for step in 1..=steps {
        // Load to the peak over the first two thirds, then unload back to one.
        let fraction = if step <= 2 * steps / 3 {
            step as f64 / (2 * steps / 3) as f64
        } else {
            1.0 - (step - 2 * steps / 3) as f64 / (steps - 2 * steps / 3) as f64
        };
        let next = stretch(1.0 + (peak_stretch - 1.0) * fraction);
        let update = combined.update(&mut state, &mut damage, &next).unwrap();
        saw_yield |= update.yielded;
        saw_damage |= update.damage > 0.0;
        assert!(
            update.damage >= previous_damage - 1e-15,
            "damage healed from {previous_damage} to {}",
            update.damage
        );
        previous_damage = update.damage;

        // The degraded equivalent stress cannot exceed the (effective) yield
        // surface after damage has reduced it.
        let current_yield = plastic.current_yield_stress(&state);
        let degraded_yield = (1.0 - update.damage) * current_yield;
        assert!(
            equivalent(&update.stress) <= degraded_yield * (1.0 + 1e-6) + 1e-9,
            "degraded equivalent stress {} exceeds {}",
            equivalent(&update.stress),
            degraded_yield
        );

        // Trapezoidal work with the nominal stress `P = τ F⁻ᵀ`.
        let current_stress = update.stress;
        let current_nominal = current_stress * next.inverse().unwrap().transpose();
        let previous_nominal = previous_stress * deformation.inverse().unwrap().transpose();
        let delta = next - deformation;
        for axis in 0..3 {
            external_work += 0.5
                * (previous_nominal.rows[axis][axis] + current_nominal.rows[axis][axis])
                * delta.rows[axis][axis];
        }
        dissipated += update.plastic_dissipation + update.damage_dissipation;
        let stored = combined
            .stored_energy_density(&state, update.damage, &next)
            .unwrap();
        let creation = external_work - stored - dissipated;
        max_creation = max_creation.max(creation);
        max_absorption = max_absorption.max(-creation);
        worst_closure = worst_closure.max(creation.abs());

        deformation = next;
        previous_stress = current_stress;
    }

    assert!(saw_yield, "the combined path must yield");
    assert!(saw_damage, "the combined path must damage");
    assert!(
        state.equivalent_plastic_strain > 0.0 && damage.damage > 0.0,
        "the combined path must leave a residual history"
    );
    assert!(
        worst_closure <= 5e-5 * external_work.max(1.0),
        "the shared ledger residual was {worst_closure:.3e} J/m³ (range [{:+.3e}, {:+.3e}])",
        -max_absorption,
        max_creation
    );
    assert!(dissipated > 0.0, "the combined model must dissipate energy");
}

#[test]
fn yield_stress_drops_with_damage() {
    let youngs = 1.0e4;
    let elastic = NeoHookean::from_youngs(youngs, POISSON, DENSITY).unwrap();
    let plastic = J2Plasticity::new(elastic, YIELD_STRESS, HARDENING).unwrap();
    // A tensile strength far beyond any stress keeps damage fixed.
    let combined = PlasticDamage::new(plastic, fracture(1.0e12, youngs));

    let virgin = PlasticDamageState::virgin();
    let damaged = PlasticDamageState {
        damage: 0.5,
        peak_strain: 0.0,
    };
    let fresh_state = PlasticState::virgin();
    assert!((combined.current_yield_stress(&fresh_state, &virgin) - YIELD_STRESS).abs() < 1e-12);
    assert!(
        (combined.current_yield_stress(&fresh_state, &damaged) - 0.5 * YIELD_STRESS).abs() < 1e-12
    );

    // A stretch whose trial von Mises stress lies between the softened and
    // undamaged surfaces: the damaged material must yield and the virgin one
    // must stay elastic.
    let deformation = stretch(1.06);
    let trial = plastic.stress(&fresh_state, &deformation).unwrap();
    let trial_equivalent = equivalent(&trial);
    assert!(
        trial_equivalent > 0.5 * YIELD_STRESS && trial_equivalent < YIELD_STRESS,
        "trial stress {trial_equivalent} must lie between the two yield surfaces"
    );

    let mut elastic_state = PlasticState::virgin();
    let mut elastic_damage = PlasticDamageState::virgin();
    let elastic_update = combined
        .update(&mut elastic_state, &mut elastic_damage, &deformation)
        .unwrap();
    assert!(!elastic_update.yielded);
    assert_eq!(elastic_update.delta_alpha, 0.0);

    let mut plastic_state = PlasticState::virgin();
    let mut damaged_damage = damaged;
    let plastic_update = combined
        .update(&mut plastic_state, &mut damaged_damage, &deformation)
        .unwrap();
    assert!(plastic_update.yielded);
    assert!(plastic_update.delta_alpha > 0.0);
    assert_eq!(plastic_update.damage, 0.5);
    assert!(
        equivalent(&plastic_update.stress) < equivalent(&elastic_update.stress),
        "damage must lower the yield stress"
    );
    let softened = 0.5 * combined.current_yield_stress(&plastic_state, &damaged_damage);
    assert!(
        (equivalent(&plastic_update.stress) - softened).abs() <= 1e-5 * softened,
        "degraded stress {} did not land on the softened yield surface {softened}",
        equivalent(&plastic_update.stress)
    );
}

#[test]
fn combined_body_step_reports_the_summed_dissipation() {
    let youngs = 1.0e4;
    let dx = 0.02;
    let length = 0.1;
    let width = 0.04;
    let geometry = Grid3D::new(
        -3.0 * dx,
        -3.0 * dx,
        -3.0 * dx,
        length + 3.0 * dx,
        width + 3.0 * dx,
        width + 3.0 * dx,
        (length / dx) as usize + 6,
        (width / dx) as usize + 6,
        (width / dx) as usize + 6,
    )
    .unwrap();
    let particles = block([0.0, 0.0, 0.0], [length, width, width], dx, DENSITY).unwrap();
    let elastic = NeoHookean::from_youngs(youngs, POISSON, DENSITY).unwrap();
    let material = PlasticDamage::new(
        J2Plasticity::new(elastic, YIELD_STRESS, HARDENING).unwrap(),
        fracture(200.0, youngs),
    );
    let mut config = PlasticConfig::new(0.1 * dx / elastic.dilatational_wave_speed());
    config.grips = Some(Grips {
        low_x: dx,
        high_x: length - dx,
        left_velocity: -0.1,
        right_velocity: 0.1,
    });
    let mut body = PlasticDamageBody::new(geometry, material, particles, config);
    let mut previous_damage = body.damage();
    let initial = body.elastic_energy();
    let mut worst_closure = 0.0_f64;
    for _ in 0..120 {
        let report = body.step().unwrap();
        assert!(
            (report.dissipated - report.plastic_dissipation - report.damage_dissipation).abs()
                < 1e-12,
            "the report must sum both dissipation channels"
        );
        let closure = report.kinetic_energy + report.elastic_energy + report.gravitational_energy
            - initial
            - report.external_work
            + report.dissipated;
        worst_closure = worst_closure.max(closure.abs());
        assert!(report.dissipated.is_finite() && report.dissipated >= 0.0);
        for (now, before) in body.damage().iter().zip(&previous_damage) {
            assert!(*now >= *before - 1e-15, "damage healed");
        }
        previous_damage = body.damage();
    }
    let report = body.report();
    assert!(report.mean_damage > 0.0, "the bar must damage");
    assert!(report.max_plastic_strain > 0.0, "the bar must yield");
    assert!(report.plastic_dissipation > 0.0);
    assert!(report.damage_dissipation > 0.0);
    assert_eq!(
        body.dissipated(),
        body.plastic_dissipation() + body.damage_dissipation()
    );
    assert!(report.grip_override_work > 0.0);
    assert!(
        (report.external_work - report.grip_kinetic_work - report.grip_override_work).abs()
            <= 1e-12 * report.external_work.abs().max(1.0)
    );
    assert!(
        worst_closure <= 1e-2 * report.dissipated.max(1.0),
        "combined body ledger residual {worst_closure:.3e} J"
    );
}
