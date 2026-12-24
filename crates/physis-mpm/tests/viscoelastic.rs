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
