//! Mass is conserved by the transfer exactly, not within a tolerance.
//!
//! Each particle's mass is split into 27 rounded B-spline shares and the exact
//! rounding residual is returned to its heaviest node, so the exact real total
//! on the grid equals the exact real total of the particles. The assertion is
//! `assert_eq!` on the two rounded totals; `node_mass_gap` then reports the
//! last-bit difference between that exact total and the stored `f64` nodes.

use physis_discir::Grid3D;
use physis_mpm::{Mpm, MpmConfig, NeoHookean, Particle, STENCIL, Walls, block};

/// Deterministic uniform samples, so the test needs no RNG dependency.
fn samples(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        })
        .collect()
}

fn scattered_body() -> Mpm {
    let material = NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
    let mut values = samples(4 * 400, 0x9e37_79b9_7f4a_7c15);
    let mut particles = Vec::with_capacity(400);
    for index in 0..400 {
        let position = [
            0.15 + 0.7 * values[4 * index],
            0.15 + 0.7 * values[4 * index + 1],
            0.15 + 0.7 * values[4 * index + 2],
        ];
        let mass = 1.0e-5 + 1.0e-3 * values[4 * index + 3];
        let mut particle = Particle::at_rest(position, mass, mass / 1000.0);
        particle.velocity = [
            values[index] - 0.5,
            values[(index + 7) % 400] - 0.5,
            values[(index + 13) % 400] - 0.5,
        ];
        particles.push(particle);
    }
    values.clear();
    let geometry = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 32, 32, 32).unwrap();
    let mut config = MpmConfig::new(5.0e-4);
    config.gravity = [0.0, 0.0, -9.81];
    Mpm::new(geometry, material, particles, config)
}

#[test]
fn every_transfer_conserves_mass_bit_for_bit() {
    let mut mpm = scattered_body();
    let initial = mpm.mass();
    let mut worst_gap = 0.0_f64;
    for step in 1..=40 {
        let report = mpm.step().unwrap();
        assert_eq!(
            report.particle_mass, report.transferred_mass,
            "step {step}: particle total {} vs transferred total {}",
            report.particle_mass, report.transferred_mass
        );
        assert_eq!(mpm.mass(), initial, "step {step}: particle total changed");
        worst_gap = worst_gap.max(
            (report.node_mass_total - report.transferred_mass).abs() / report.transferred_mass,
        );
    }
    println!(
        "mass: {} steps, total {initial:.17e} kg, worst stored-node gap {worst_gap:.3e}",
        40
    );
    assert!(worst_gap < 1e-15, "node mass gap {worst_gap:e}");

    let cubic_nodes = 4 * 4 * 4;
    let ratio = cubic_nodes as f64 / STENCIL as f64;
    println!(
        "cubic B-spline stencil work: {ratio:.3}x the quadratic stencil \
         ({cubic_nodes} vs {STENCIL} nodes)"
    );
    assert_eq!(STENCIL, 27);
    assert!((ratio - 2.4).abs() < 0.05);
}

#[test]
fn clamping_at_a_wall_does_not_lose_mass() {
    // Particles pushed into the wall stencil merge weights into the boundary
    // node; the merge must not drop the weight.
    let material = NeoHookean::from_youngs(2.0e5, 0.3, 1000.0).unwrap();
    let particles = block([0.0, 0.0, 0.0], [0.1, 0.1, 0.1], 0.0125, 1000.0).unwrap();
    let geometry = Grid3D::new(0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 10, 10, 10).unwrap();
    let mut config = MpmConfig::new(1.0e-4);
    config.gravity = [0.0, 0.0, -9.81];
    config.walls = Walls::boxed_no_slip();
    let mut mpm = Mpm::new(geometry, material, particles, config);
    let initial = mpm.mass();
    for _ in 0..20 {
        let report = mpm.step().unwrap();
        assert_eq!(report.particle_mass, report.transferred_mass);
        assert_eq!(mpm.mass(), initial);
    }
    println!("clamped walls: total {initial:.17e} kg held for 20 steps");
}
