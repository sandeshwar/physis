//! A stress-free body under gravity must follow the analytic parabola.
//!
//! The body is a cube of neo-Hookean material released from `F = I`, where the
//! stress vanishes identically, so gravity is the only force. The staggered
//! (leapfrog) grid integration makes `x(t) = x₀ + v₀t + ½gt²` exact for a
//! constant acceleration; what this test measures is the residual error of the
//! B-spline transfer, not of a first-order time integrator.
//!
//! Reports label the staggered (shadow) velocity time explicitly: after a step
//! the particle velocity and momentum are at `velocity_time = time - dt/2`,
//! while positions and deformation are at `time`. The total energy is reported
//! as the consistent leapfrog shadow energy
//! `K(v^{n+1/2}) + ½(V_g^n + V_g^{n+1})`, so the gravity diagnostic is constant
//! rather than drifting at O(dt) when a half-step kinetic energy is paired with
//! an integer-step potential.

use physis_discir::Grid3D;
use physis_mpm::{Mpm, MpmConfig, NeoHookean, block};

const GRAVITY: [f64; 3] = [0.0, 0.0, -9.81];
const INITIAL_VELOCITY: [f64; 3] = [0.3, 0.2, 0.1];
const STEPS: usize = 50;
const DT: f64 = 1.0e-3;

fn falling_body() -> Mpm {
    let material = NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
    let particles = block([0.35, 0.35, 0.35], [0.65, 0.65, 0.65], 0.05, 1000.0).unwrap();
    let geometry = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 40, 40, 40).unwrap();
    let mut config = MpmConfig::new(DT);
    config.gravity = GRAVITY;
    let mut mpm = Mpm::new(geometry, material, particles, config);
    for particle in mpm.particles_mut() {
        particle.velocity = INITIAL_VELOCITY;
    }
    mpm
}

/// Centre of mass.
fn centroid(mpm: &Mpm) -> [f64; 3] {
    let mut out = [0.0; 3];
    let mut total = 0.0;
    for particle in mpm.particles() {
        total += particle.mass;
        for (component, position) in out.iter_mut().zip(particle.position) {
            *component += particle.mass * position;
        }
    }
    for component in &mut out {
        *component /= total;
    }
    out
}

/// Analytic displacement `v₀t + ½gt²` at `time`.
fn analytic_displacement(time: f64) -> [f64; 3] {
    let mut out = [0.0; 3];
    for (axis, component) in out.iter_mut().enumerate() {
        *component = INITIAL_VELOCITY[axis] * time + 0.5 * GRAVITY[axis] * time * time;
    }
    out
}

#[test]
fn free_fall_matches_the_analytic_parabola() {
    let mut mpm = falling_body();
    let start = centroid(&mpm);
    let mass = mpm.mass();
    let mut worst = 0.0_f64;
    let mut worst_momentum = 0.0_f64;
    let initial_total = mpm.energies()[3];
    let mut first_shadow = initial_total;
    let mut worst_shadow_drift = 0.0_f64;
    let mut worst_instantaneous_drift = 0.0_f64;

    for step in 0..STEPS {
        let report = mpm.step().unwrap();
        let analytic = analytic_displacement(report.time);
        let traveled = analytic
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let position = centroid(&mpm);
        for axis in 0..3 {
            let numeric = position[axis] - start[axis];
            worst = worst.max((numeric - analytic[axis]).abs() / traveled);
        }
        // The reported momentum is the shadow momentum at velocity_time, not at
        // the integer report time.
        assert!((report.velocity_time - (report.time - 0.5 * DT)).abs() < 1e-14);
        let momentum = mpm.momentum();
        for axis in 0..3 {
            let expected = mass * (INITIAL_VELOCITY[axis] + GRAVITY[axis] * report.velocity_time);
            worst_momentum =
                worst_momentum.max((momentum[axis] - expected).abs() / expected.abs().max(1e-12));
        }
        if step == 0 {
            first_shadow = report.total_energy;
        }
        let scale = first_shadow.abs().max(1.0);
        worst_shadow_drift =
            worst_shadow_drift.max((report.total_energy - first_shadow).abs() / scale);
        let instantaneous =
            report.kinetic_energy + report.elastic_energy + report.gravitational_energy;
        worst_instantaneous_drift = worst_instantaneous_drift
            .max((instantaneous - initial_total).abs() / initial_total.abs().max(1.0));
    }

    let time = DT * STEPS as f64;
    let analytic = analytic_displacement(time);
    let final_state = centroid(&mpm);
    let numeric = [
        final_state[0] - start[0],
        final_state[1] - start[1],
        final_state[2] - start[2],
    ];
    let traveled = analytic.iter().map(|v| v * v).sum::<f64>().sqrt();
    let velocity_time = mpm.velocity_time();
    assert!((velocity_time - (time - 0.5 * DT)).abs() < 1e-14);
    let mut expected_momentum = [0.0; 3];
    for axis in 0..3 {
        expected_momentum[axis] = mass * (INITIAL_VELOCITY[axis] + GRAVITY[axis] * velocity_time);
    }
    println!("free fall: {STEPS} steps of {DT:e} s, |x| travelled = {traveled:.6e} m");
    println!("  worst relative error = {worst:.3e}");
    println!("  analytic {analytic:?}, numeric {numeric:?}");
    println!(
        "  velocity_time = {velocity_time:.6e} s (report time {time:.6e} s), momentum relative error {worst_momentum:.3e}, m·v {:?} vs expected {:?}",
        mpm.momentum(),
        expected_momentum
    );
    println!(
        "  shadow energy {first_shadow:.12e} J, worst drift {worst_shadow_drift:.3e}; raw instantaneous energy worst drift {worst_instantaneous_drift:.3e}"
    );

    assert!(worst < 1e-3, "relative deviation {worst:e} exceeds 1e-3");
    assert!(
        worst_momentum < 1e-9,
        "shadow momentum at velocity_time drifted by {worst_momentum:.3e}"
    );
    // The consistent shadow energy is constant for free fall (the only offset
    // from t=0 is the O(dt²) first-step midpoint term).
    assert!(
        worst_shadow_drift < 1e-10,
        "shadow energy drifted by {worst_shadow_drift:.3e}"
    );
    // Pairing a half-step kinetic energy with an integer-step potential is the
    // inconsistent diagnostic that drifted at O(dt).
    assert!(
        worst_instantaneous_drift > 1e-4,
        "raw instantaneous energy should show the O(dt) drift, saw {worst_instantaneous_drift:.3e}"
    );
    // The body is stress-free throughout, so it must not deform at all.
    for particle in mpm.particles() {
        for row in 0..3 {
            for column in 0..3 {
                let expected = if row == column { 1.0 } else { 0.0 };
                assert!(
                    (particle.deformation.rows[row][column] - expected).abs() < 1e-9,
                    "deformation {} at ({row}, {column})",
                    particle.deformation.rows[row][column]
                );
            }
        }
    }
}
