//! Standard linear solid validation: relaxation, creep and the elastic limit.
//!
//! The material is the neo-Hookean core with a Maxwell branch of relaxation
//! time `τ` carrying a fraction `1 − r` of the stiffness.
//!
//! - **Relaxation** holds the deformation fixed and measures the decay of the
//!   overstress `σ(t) − σ_eq` against `exp(−t/τ)`.
//! - **Creep** holds the nominal uniaxial stress fixed, solves for the
//!   deformation with zero lateral stress, and compares the strain at `t = 10τ`
//!   with the equilibrium neo-Hookean strain.
//! - **Elastic limit** sets `τ = ∞` and compares the viscoelastic solver with
//!   the elastic [`Mpm`] path bit for bit.

use physis_discir::Grid3D;
use physis_mpm::viscoelastic::{Viscoelastic, ViscoelasticBody, ViscoelasticState};
use physis_mpm::{Mat3, Mpm, MpmConfig, NeoHookean, block};

const YOUNGS: f64 = 1.0e4;
const POISSON: f64 = 0.3;
const DENSITY: f64 = 1000.0;
const RELAXED_FRACTION: f64 = 0.5;
const RELAXATION_TIME: f64 = 0.05;

fn material() -> Viscoelastic {
    Viscoelastic::from_youngs(YOUNGS, POISSON, DENSITY, RELAXED_FRACTION, RELAXATION_TIME).unwrap()
}

fn uniaxial_tensor(stretch: f64, lateral: f64) -> Mat3 {
    Mat3::diag([stretch, lateral, lateral])
}

/// First Piola–Kirchhoff stress `P = τ F⁻ᵀ`.
fn nominal_stress(material: &Viscoelastic, state: &ViscoelasticState, f: &Mat3) -> Mat3 {
    let tau = material.stress(state, f).unwrap();
    tau * f.inverse().unwrap().transpose()
}

/// Equilibrium nominal stress `P_eq = τ_eq F⁻ᵀ`.
fn equilibrium_nominal(material: &Viscoelastic, f: &Mat3) -> Mat3 {
    let tau = material.equilibrium_stress(f).unwrap();
    tau * f.inverse().unwrap().transpose()
}

/// Rotation by `angle` about `axis` (Rodrigues).
fn rotation(axis: [f64; 3], angle: f64) -> Mat3 {
    let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    let [x, y, z] = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
    let (s, c) = (angle.sin(), angle.cos());
    let t = 1.0 - c;
    Mat3::from_rows([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * y * x + s * z, t * y * y + c, t * y * z - s * x],
        [t * z * x - s * y, t * z * y + s * x, t * z * z + c],
    ])
}

fn assert_matrices_close(actual: &Mat3, expected: &Mat3, tolerance: f64, what: &str) {
    let scale = expected.frobenius_squared().sqrt().max(1.0);
    for row in 0..3 {
        for column in 0..3 {
            let difference = (actual.rows[row][column] - expected.rows[row][column]).abs();
            assert!(
                difference <= tolerance * scale,
                "{what} ({row},{column}): {} vs {} (diff {difference:.3e})",
                actual.rows[row][column],
                expected.rows[row][column]
            );
        }
    }
}

/// First Piola stress `P = τ F⁻ᵀ` for the current state.
fn nominal(material: &Viscoelastic, state: &ViscoelasticState, f: &Mat3) -> Mat3 {
    material.stress(state, f).unwrap() * f.inverse().unwrap().transpose()
}

/// Solves for the lateral stretch that makes `P_yy = 0` at fixed axial stretch.
///
/// Returns the trial deformation and the state after one creep step (or the
/// equilibrium state when `equilibrium` is true).
fn lateral_stretch(
    material: &Viscoelastic,
    state: &ViscoelasticState,
    dt: f64,
    axial: f64,
    equilibrium: bool,
) -> (Mat3, ViscoelasticState) {
    let mut low = 0.5_f64;
    let mut high = 1.5_f64;
    let mut best = uniaxial_tensor(axial, 1.0);
    let mut best_state = *state;
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        let trial = uniaxial_tensor(axial, middle);
        let mut next = *state;
        let lateral = if equilibrium {
            equilibrium_nominal(material, &trial).rows[1][1]
        } else {
            next.advance(material, &trial, dt).unwrap();
            nominal_stress(material, &next, &trial).rows[1][1]
        };
        if lateral > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
        best = trial;
        best_state = next;
    }
    (best, best_state)
}

/// Solves the constant-load creep boundary-value problem for the axial stretch.
fn creep_step(
    material: &Viscoelastic,
    state: &ViscoelasticState,
    dt: f64,
    load: f64,
    equilibrium: bool,
) -> (f64, Mat3) {
    let mut low = 1.0_f64;
    let mut high = 1.5_f64;
    let mut best = 1.0_f64;
    let mut best_f = uniaxial_tensor(1.0, 1.0);
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        let (trial, next) = lateral_stretch(material, state, dt, middle, equilibrium);
        let axial = if equilibrium {
            equilibrium_nominal(material, &trial).rows[0][0]
        } else {
            nominal_stress(material, &next, &trial).rows[0][0]
        };
        if axial > load {
            high = middle;
        } else {
            low = middle;
        }
        best = middle;
        best_f = trial;
    }
    (best, best_f)
}

#[test]
fn relaxation_decays_as_exp_within_2_percent() {
    let material = material();
    let strain = 1.0e-3;
    let deformation = uniaxial_tensor(1.0 + strain, 1.0 - POISSON * strain);
    let mut state = ViscoelasticState::equilibrated(&material, &deformation).unwrap();
    let initial = material.stress(&state, &deformation).unwrap().rows[0][0];
    let equilibrium = material.equilibrium_stress(&deformation).unwrap().rows[0][0];
    let overstress = initial - equilibrium;
    let dt = RELAXATION_TIME / 50.0;
    let steps = 200;
    let mut worst = 0.0_f64;
    for step in 1..=steps {
        state.advance(&material, &deformation, dt).unwrap();
        let stress = material.stress(&state, &deformation).unwrap().rows[0][0];
        let expected = overstress * (-(step as f64) * dt / RELAXATION_TIME).exp();
        let actual = stress - equilibrium;
        worst = worst.max((actual - expected).abs() / expected.abs());
    }
    println!(
        "relaxation: fixed strain {strain}, max deviation from exp(-t/tau) over {steps} steps = {:.3e}%",
        100.0 * worst
    );
    assert!(
        worst < 0.02,
        "relaxation deviates from exp(-t/tau) by {:.4}%",
        100.0 * worst
    );
}

#[test]
fn creep_approaches_the_equilibrium_strain_within_2_percent() {
    let material = material();
    // A small load so the response stays in the linear regime: the equilibrium
    // strain is about sigma / (r E) = 10 / 5000 = 0.2 %.
    let load = 10.0_f64;
    let dt = RELAXATION_TIME / 20.0;
    let steps = 200; // t = 10 tau
    let equilibrium = creep_step(&material, &ViscoelasticState::at_rest(), dt, load, true);
    let equilibrium_strain = equilibrium.0 - 1.0;
    let mut state = ViscoelasticState::at_rest();
    let mut axial = 1.0_f64;
    let mut previous = 1.0_f64;
    let mut monotone = true;
    for _ in 0..steps {
        let (next, trial) = creep_step(&material, &state, dt, load, false);
        state.advance(&material, &trial, dt).unwrap();
        if next < previous - 1e-12 {
            monotone = false;
        }
        previous = next;
        axial = next;
    }
    let creep_strain = axial - 1.0;
    let error = (creep_strain - equilibrium_strain).abs() / equilibrium_strain.abs();
    println!(
        "creep: equilibrium strain {equilibrium_strain:.6e}, strain at t=10tau {creep_strain:.6e} ({:+.3}%), monotone {monotone}",
        100.0 * (creep_strain - equilibrium_strain) / equilibrium_strain
    );
    assert!(monotone, "creep was not monotone");
    assert!(
        error < 0.02,
        "creep strain {creep_strain:.6e} differs from equilibrium {equilibrium_strain:.6e} by {:.3}%",
        100.0 * error
    );
}

#[test]
fn infinite_relaxation_reproduces_the_elastic_path_bitwise() {
    let elastic = NeoHookean::from_youngs(2.0e5, 0.3, DENSITY).unwrap();
    let viscoelastic = Viscoelastic::new(elastic, RELAXED_FRACTION, f64::INFINITY).unwrap();
    assert!(viscoelastic.is_elastic_limit());

    let make_particles = || {
        let mut particles = block([0.35, 0.35, 0.35], [0.65, 0.65, 0.65], 0.05, DENSITY).unwrap();
        for particle in particles.iter_mut() {
            let x = particle.position[0] - 0.5;
            particle.velocity = [0.2 * x, 0.0, 0.0];
        }
        particles
    };
    let geometry = || Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 40, 40, 40).unwrap();
    let mut config = MpmConfig::new(1.0e-3);
    config.gravity = [0.0, 0.0, -9.81];

    let mut elastic_body = Mpm::new(geometry(), elastic, make_particles(), config);
    let mut visco_body =
        ViscoelasticBody::new(geometry(), viscoelastic, make_particles(), config).unwrap();

    for step in 0..50 {
        let elastic_report = elastic_body.step().unwrap();
        let visco_report = visco_body.step().unwrap();
        assert_eq!(
            visco_body.particles(),
            elastic_body.particles(),
            "particles diverged at step {step}"
        );
        assert_eq!(
            visco_report.kinetic_energy, elastic_report.kinetic_energy,
            "kinetic energy diverged at step {step}"
        );
        assert_eq!(
            visco_report.elastic_energy, elastic_report.elastic_energy,
            "elastic energy diverged at step {step}"
        );
        assert_eq!(
            visco_report.total_energy, elastic_report.total_energy,
            "total energy diverged at step {step}"
        );
        assert_eq!(visco_report.particle_mass, visco_report.transferred_mass);
    }
    println!("elastic limit: 50 steps bit-identical to Mpm (particles and energies)");
}

#[test]
fn finite_rotation_keeps_overstress_objective() {
    let material = material();
    let stretch = uniaxial_tensor(1.02, 0.994);
    let axes = [[1.0, 2.0, 3.0], [0.0, 0.0, 1.0]];
    let angle = 1.15_f64;
    let dt = RELAXATION_TIME / 25.0;

    for axis in axes {
        let rotation = rotation(axis, angle);
        let mut unrotated = ViscoelasticState::equilibrated(&material, &stretch).unwrap();
        let mut rotated =
            ViscoelasticState::equilibrated(&material, &(rotation * stretch)).unwrap();

        // A pure finite rigid rotation after instantaneous loading and relaxation:
        // the reference-frame elastic strain is unchanged, the spatial overstress
        // and stress rotate as R (·) Rᵀ.
        for step in 0..40 {
            let factor = 1.0 + 0.002 * (step as f64 / 40.0);
            let unrotated_f = uniaxial_tensor(1.0 + 0.02 * factor, 1.0 - 0.006 * factor);
            let rotated_f = rotation * unrotated_f;
            unrotated.advance(&material, &unrotated_f, dt).unwrap();
            rotated.advance(&material, &rotated_f, dt).unwrap();
            let q_unrotated = material.stress(&unrotated, &unrotated_f).unwrap();
            let q_rotated = material.stress(&rotated, &rotated_f).unwrap();
            let expected = rotation * q_unrotated * rotation.transpose();
            assert_matrices_close(&q_rotated, &expected, 1e-10, "stress objectivity");
            assert_matrices_close(
                &rotated.elastic_strain(),
                &unrotated.elastic_strain(),
                1e-12,
                "reference elastic strain invariance",
            );
            let energy_unrotated = material
                .total_energy_density(&unrotated, &unrotated_f)
                .unwrap();
            let energy_rotated = material.total_energy_density(&rotated, &rotated_f).unwrap();
            assert!(
                (energy_unrotated - energy_rotated).abs() <= 1e-10 * energy_unrotated.max(1e-12),
                "free energy changed under rotation: {energy_unrotated} vs {energy_rotated}"
            );
        }

        // Now a pure finite rotation at fixed stretch: the state and overstress
        // must co-rotate exactly with the body.
        let mut state = ViscoelasticState::equilibrated(&material, &stretch).unwrap();
        for _ in 0..10 {
            state.advance(&material, &stretch, dt).unwrap();
        }
        let mut rotated_state = state;
        let rotated_deformation = rotation * stretch;
        state.advance(&material, &stretch, dt).unwrap();
        rotated_state
            .advance(&material, &rotated_deformation, dt)
            .unwrap();
        let unrotated_answer = material.stress(&state, &stretch).unwrap();
        let rotated_answer = material
            .stress(&rotated_state, &rotated_deformation)
            .unwrap();
        let expected = rotation * unrotated_answer * rotation.transpose();
        assert_matrices_close(&rotated_answer, &expected, 1e-10, "rotated stress");
        let q_expected =
            rotation * state.overstress_at(&material, &stretch).unwrap() * rotation.transpose();
        assert_matrices_close(
            &rotated_state.overstress(),
            &q_expected,
            1e-10,
            "rotated overstress",
        );
    }
    println!(
        "finite rotation: objective overstress/stress at angle {angle} rad for {} axes",
        axes.len()
    );
}

#[test]
fn maxwell_free_energy_and_viscous_dissipation_close_the_ledger() {
    let material = material();
    // A finite multiaxial path: uniaxial stretch, shear, then a rigid rotation.
    let path = |step: usize, total: usize| -> Mat3 {
        let t = step as f64 / total as f64;
        let axial = 1.0 + 0.06 * t;
        let lateral = 1.0 - 0.3 * (axial - 1.0);
        let shear = 0.08 * t;
        Mat3::from_rows([
            [axial, shear, 0.0],
            [0.0, lateral, 0.0],
            [0.0, 0.0, lateral],
        ])
    };
    let steps = 400;
    let dt = RELAXATION_TIME / 20.0;
    let mut state = ViscoelasticState::at_rest();
    let mut previous_f = Mat3::IDENTITY;
    let mut previous_p = nominal(&material, &state, &previous_f);
    let initial_psi = material.total_energy_density(&state, &previous_f).unwrap();
    let mut work = 0.0_f64;
    let mut dissipated = 0.0_f64;
    let mut maxwell_after = 0.0_f64;
    let mut worst_closure = 0.0_f64;
    for step in 1..=steps {
        let raw = path(step, steps);
        // Rotate the whole path by a growing finite angle to exercise objectivity.
        let angle = 0.8 * step as f64 / steps as f64;
        let r = rotation([0.3, -0.5, 0.8], angle);
        let next_f = r * raw;
        let increment = state
            .advance_with_dissipation(&material, &next_f, dt)
            .unwrap();
        assert!(
            increment >= -1e-12 * material.instantaneous().mu(),
            "negative viscous dissipation {increment}"
        );
        let next_p = nominal(&material, &state, &next_f);
        let delta = next_f - previous_f;
        for row in 0..3 {
            for column in 0..3 {
                work += 0.5
                    * (previous_p.rows[row][column] + next_p.rows[row][column])
                    * delta.rows[row][column];
            }
        }
        dissipated += increment;
        let psi_next = material.total_energy_density(&state, &next_f).unwrap();
        let closure = work - (psi_next - initial_psi) - dissipated;
        worst_closure = worst_closure.max(closure.abs());
        maxwell_after = material.maxwell_energy_density(&state);
        previous_f = next_f;
        previous_p = next_p;
    }
    let scale = work.abs().max(dissipated).max(1e-12);
    println!(
        "viscoelastic material ledger: work {work:.6e} J/m3, dissipated {dissipated:.6e} J/m3, maxwell energy {maxwell_after:.6e} J/m3, worst closure {worst_closure:.3e} J/m3 ({:.3}%)",
        100.0 * worst_closure / scale
    );
    assert!(dissipated > 0.0 && maxwell_after > 0.0);
    assert!(
        worst_closure <= 2e-3 * scale,
        "material-point free-energy ledger residual {worst_closure:.3e} J/m3 vs scale {scale:.3e}"
    );
}

#[test]
fn body_reports_maxwell_energy_and_dissipation_in_the_total_ledger() {
    // The first axial mode of the 25-cell bar from `energy.rs`, where the
    // elastic MPM path is known to keep its shadow energy to well under 2 %.
    const BAR_LENGTH: f64 = 0.5;
    const BAR_WIDTH: f64 = 0.04;
    const CELLS: usize = 25;
    const AMPLITUDE: f64 = 0.002;
    const PADDING: usize = 3;
    let instantaneous = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let make_body = |material: Viscoelastic| -> ViscoelasticBody {
        let dx = BAR_LENGTH / CELLS as f64;
        let pad = PADDING as f64 * dx;
        let across = (BAR_WIDTH / dx).round() as usize;
        let geometry = Grid3D::new(
            -pad,
            -pad,
            -pad,
            BAR_LENGTH + pad,
            BAR_WIDTH + pad,
            BAR_WIDTH + pad,
            CELLS + 2 * PADDING,
            across + 2 * PADDING,
            across + 2 * PADDING,
        )
        .unwrap();
        let mut particles = block(
            [0.0, 0.0, 0.0],
            [BAR_LENGTH, BAR_WIDTH, BAR_WIDTH],
            dx,
            DENSITY,
        )
        .unwrap();
        for particle in particles.iter_mut() {
            let phase = std::f64::consts::PI * particle.position[0] / BAR_LENGTH;
            let strain = -AMPLITUDE * std::f64::consts::PI / BAR_LENGTH * phase.sin();
            particle.position[0] += AMPLITUDE * phase.cos();
            particle.deformation =
                Mat3::diag([1.0 + strain, 1.0 - POISSON * strain, 1.0 - POISSON * strain]);
        }
        let dt = 0.1 * dx / instantaneous.dilatational_wave_speed();
        let config = MpmConfig::new(dt);
        ViscoelasticBody::new(geometry, material, particles, config).unwrap()
    };

    // Elastic-limit reference for the pure transfer/leapfrog energy wobble.
    let elastic_limit = Viscoelastic::new(instantaneous, RELAXED_FRACTION, f64::INFINITY).unwrap();
    let mut reference = make_body(elastic_limit);
    let mut reference_first = 0.0_f64;
    let mut reference_worst = 0.0_f64;
    for step in 0..200 {
        let report = reference.step().unwrap();
        if step == 0 {
            reference_first = report.total_energy;
        }
        reference_worst = reference_worst
            .max((report.total_energy - reference_first).abs() / reference_first.abs());
    }
    let material = material();
    let mut body = make_body(material);
    let initial = body.stored_energies();
    assert!(
        initial[0] > 0.0 && initial[1] > 0.0,
        "both equilibrium and Maxwell branches must store energy: {initial:?}"
    );
    assert!(
        (initial[2] - (initial[0] + initial[1])).abs() <= 1e-15 * initial[2].abs(),
        "total stored free energy must be equilibrium + Maxwell: {initial:?}"
    );
    let report0 = body.report();
    assert_eq!(report0.equilibrium_energy, initial[0]);
    assert_eq!(report0.maxwell_energy, initial[1]);
    assert_eq!(report0.elastic_energy, initial[2]);
    assert_eq!(report0.dissipated, 0.0);

    let mut first_conserved = 0.0_f64;
    let mut worst_drift = 0.0_f64;
    let mut max_dissipated = 0.0_f64;
    for step in 0..200 {
        let report = body.step().unwrap();
        let conserved = report.total_energy + report.dissipated;
        if step == 0 {
            first_conserved = conserved;
        }
        worst_drift =
            worst_drift.max((conserved - first_conserved).abs() / first_conserved.abs().max(1e-12));
        max_dissipated = max_dissipated.max(report.dissipated);
        assert!(report.maxwell_energy >= 0.0);
        assert_eq!(
            report.elastic_energy,
            report.equilibrium_energy + report.maxwell_energy
        );
    }
    let final_report = body.report();
    println!(
        "viscoelastic body: initial stored {:.6e} J (eq {:.6e}, maxwell {:.6e}), final maxwell {:.6e} J, dissipated {:.6e} J, shadow-energy+dissipated worst drift {:.3}% (elastic reference {:.3}%)",
        initial[2],
        initial[0],
        initial[1],
        final_report.maxwell_energy,
        final_report.dissipated,
        100.0 * worst_drift,
        100.0 * reference_worst
    );
    assert!(max_dissipated > 0.0 && final_report.dissipated > 0.0);
    assert!(
        worst_drift < 0.05,
        "viscoelastic body total-energy+dissipation drifted by {:.2}%",
        100.0 * worst_drift
    );
}
