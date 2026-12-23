//! A stress-free body under gravity must follow the analytic parabola.
//!
//! The body is a cube of neo-Hookean material released from `F = I`, where the
//! stress vanishes identically, so gravity is the only force. The staggered
//! (leapfrog) grid integration makes `x(t) = x₀ + v₀t + ½gt²` exact for a
//! constant acceleration; what this test measures is the residual error of the
//! B-spline transfer, not of a first-order time integrator.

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

    for _ in 0..STEPS {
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
    // Velocities are staggered: the report holds v at t - dt/2.
    let mut expected_momentum = [0.0; 3];
    for axis in 0..3 {
        expected_momentum[axis] =
            mass * (INITIAL_VELOCITY[axis] + GRAVITY[axis] * (time - 0.5 * DT));
    }
    println!("free fall: {STEPS} steps of {DT:e} s, |x| travelled = {traveled:.6e} m");
    println!("  worst relative error = {worst:.3e}");
    println!("  analytic {analytic:?}, numeric {numeric:?}");
    println!(
        "  momentum at t-dt/2: {:?}, m·v {:?}",
        mpm.momentum(),
        expected_momentum
    );

    assert!(worst < 1e-3, "relative deviation {worst:e} exceeds 1e-3");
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
