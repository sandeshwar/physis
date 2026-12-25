//! Three-dimensional MPM–fluid coupling validation.
//!
//! The companion [`coupling`](coupling.rs) suite settles a compact block in a
//! periodic cube. This suite exercises a genuine three-dimensional spherical
//! body: a lattice sphere of material points whose total rest volume matches
//! the effective sphere, settling in an anisotropic `x × y × z` fluid box.
//! The sphere is stiff (`E = 1e5 Pa`) so it translates rather than deforms,
//! and the exchange is the same Stokes / Schiller–Naumann drag the coupling
//! module supplies.
//!
//! The tests check
//!
//! * the terminal velocity against the Stokes law with the Schiller–Naumann
//!   correction at the reported Reynolds number,
//! * that a neutrally buoyant sphere kicked in an oblique 3D direction decays
//!   with a bounded excursion,
//! * that the body + fluid momentum ledger closes every step, and
//! * that the 3D sphere result agrees with the 2D-ish block reference within
//!   the Reynolds and discretisation differences.

use physis_discir::Grid3D;
use physis_mpm::coupling::{Coupling, CouplingConfig, DragModel};
use physis_mpm::{NeoHookean, Particle, block};

const FLUID_DENSITY: f64 = 1000.0;
const DYNAMIC_VISCOSITY: f64 = 0.5;
const EFFECTIVE_RADIUS: f64 = 1.0e-3;
const GRAVITY: f64 = 9.81;
const DT: f64 = 2.0e-3;

/// Physical extents of the 3D fluid box (x × y × z), in metres.
const BOX: [f64; 3] = [1.0, 1.0, 1.2];
/// Cells along each axis; together with `BOX` this gives `h = 0.05 m`.
const CELLS: [usize; 3] = [20, 20, 24];
/// Lattice spacing of the spherical particle cluster.
const PARTICLE_SPACING: f64 = 0.5 * EFFECTIVE_RADIUS;

fn sphere_volume(radius: f64) -> f64 {
    4.0 * std::f64::consts::PI * radius.powi(3) / 3.0
}

/// A lattice sphere of material points whose rest volumes sum to the sphere.
fn sphere(centre: [f64; 3], radius: f64, density: f64) -> Vec<Particle> {
    let bins = (2.0 * radius / PARTICLE_SPACING).ceil() as usize;
    let mut positions = Vec::new();
    for k in 0..bins {
        for j in 0..bins {
            for i in 0..bins {
                let offset = [
                    (i as f64 + 0.5) * PARTICLE_SPACING - radius,
                    (j as f64 + 0.5) * PARTICLE_SPACING - radius,
                    (k as f64 + 0.5) * PARTICLE_SPACING - radius,
                ];
                let squared: f64 = offset.iter().map(|value| value * value).sum();
                if squared <= radius * radius {
                    positions.push([
                        centre[0] + offset[0],
                        centre[1] + offset[1],
                        centre[2] + offset[2],
                    ]);
                }
            }
        }
    }
    let volume = sphere_volume(radius) / positions.len() as f64;
    let mass = density * volume;
    positions
        .into_iter()
        .map(|position| Particle::at_rest(position, mass, volume))
        .collect()
}

fn box_centre() -> [f64; 3] {
    [0.5 * BOX[0], 0.5 * BOX[1], 0.5 * BOX[2]]
}

fn box_grid() -> Grid3D {
    Grid3D::new(
        0.0, 0.0, 0.0, BOX[0], BOX[1], BOX[2], CELLS[0], CELLS[1], CELLS[2],
    )
    .unwrap()
}

fn sphere_pair(density: f64) -> Coupling {
    let geometry = box_grid();
    let material = NeoHookean::from_youngs(1.0e5, 0.3, density).unwrap();
    let particles = sphere(box_centre(), EFFECTIVE_RADIUS, density);
    let config = CouplingConfig::new(DT, FLUID_DENSITY, DYNAMIC_VISCOSITY, EFFECTIVE_RADIUS)
        .with_gravity([0.0, 0.0, -GRAVITY])
        .with_drag(DragModel::SchillerNaumann);
    Coupling::new(geometry, material, particles, config).unwrap()
}

fn mean_velocity(coupling: &Coupling) -> [f64; 3] {
    let mut total = [0.0; 3];
    let mut mass = 0.0;
    for particle in coupling.mpm().particles() {
        mass += particle.mass;
        for (component, velocity) in total.iter_mut().zip(particle.velocity) {
            *component += particle.mass * velocity;
        }
    }
    total.map(|value| value / mass)
}

/// Largest `‖F − I‖` over the body, measuring how far it is from rigid.
fn worst_distortion(coupling: &Coupling) -> f64 {
    coupling
        .mpm()
        .particles()
        .iter()
        .map(|particle| {
            (particle.deformation - physis_mpm::Mat3::IDENTITY)
                .frobenius_squared()
                .sqrt()
        })
        .fold(0.0_f64, f64::max)
}

/// `Re = ρ_f |v| 2a / μ`.
fn reynolds(velocity: f64) -> f64 {
    FLUID_DENSITY * velocity.abs() * 2.0 * EFFECTIVE_RADIUS / DYNAMIC_VISCOSITY
}

#[test]
fn sphere_settles_at_stokes_terminal_velocity() {
    let body_density = 2000.0;
    let mut coupling = sphere_pair(body_density);
    let steps = 100;
    let mut samples = Vec::new();
    let mut worst_ledger = 0.0_f64;
    let mut worst_divergence = 0.0_f64;
    for _ in 0..steps {
        let step = coupling.step().unwrap();
        worst_ledger = worst_ledger.max(step.ledger_relative);
        worst_divergence = worst_divergence.max(step.max_divergence);
        if step.step.is_multiple_of(20) {
            println!(
                "  step {:3}: |v_z| = {:.6e} m/s, ledger = {:.2e}",
                step.step,
                -mean_velocity(&coupling)[2],
                step.ledger_relative
            );
        }
        if step.step > steps - 30 {
            samples.push(mean_velocity(&coupling)[2]);
        }
    }
    let measured_signed: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
    let measured = -measured_signed;

    let delta_rho = body_density - FLUID_DENSITY;
    let analytic = 2.0 * delta_rho * GRAVITY * EFFECTIVE_RADIUS.powi(2) / (9.0 * DYNAMIC_VISCOSITY);
    let reynolds = reynolds(measured);
    let schiller = 1.0 + 0.15 * reynolds.powf(0.687);
    let corrected = analytic / schiller;
    let relative = (measured - corrected).abs() / corrected;

    println!(
        "3D sphere settling: {} particles, {steps} steps of {DT:e} s, ρ_p = {body_density} kg/m³, a = {EFFECTIVE_RADIUS:e} m",
        coupling.mpm().particles().len()
    );
    println!("  measured terminal velocity = {measured:.6e} m/s");
    println!("  Stokes v_t                 = {analytic:.6e} m/s");
    println!(
        "  Re                         = {reynolds:.3e} (Schiller–Naumann factor {schiller:.6})"
    );
    println!(
        "  corrected v_t              = {corrected:.6e} m/s (relative error {:.3}%)",
        100.0 * relative
    );
    println!(
        "  worst ledger residual      = {worst_ledger:.3e}, worst |div v| = {worst_divergence:.3e}"
    );
    println!(
        "  centroid drift             = {:.6e} m, worst ‖F − I‖ = {:.3e}",
        -coupling.centroid()[2] + box_centre()[2],
        worst_distortion(&coupling)
    );
    assert!(
        relative < 0.10,
        "terminal velocity {measured:e} differs from {corrected:e} by {:.2}%",
        100.0 * relative
    );
    assert!(
        reynolds < 0.1,
        "Re = {reynolds:e} is outside the Stokes regime"
    );
    assert!(
        worst_ledger < 1.0e-10,
        "worst ledger residual {worst_ledger:e}"
    );
    assert!(
        worst_divergence < 1.0e-8,
        "worst divergence {worst_divergence:e}"
    );
    assert!(
        worst_distortion(&coupling) < 1.0e-4,
        "the stiff sphere deformed by {:e}",
        worst_distortion(&coupling)
    );
    assert_eq!(coupling.steps(), steps);
}

#[test]
fn neutrally_buoyant_sphere_excursion_is_bounded() {
    let body_density = FLUID_DENSITY;
    let steps: usize = 80;
    let initial_speed = 1.0e-3;
    let kick = initial_speed / 3.0_f64.sqrt();
    // Oblique kick: every staggered face family sees a non-zero velocity.
    let mut positive = sphere_pair(body_density);
    let mut negative = sphere_pair(body_density);
    for particle in positive.mpm_mut().particles_mut() {
        particle.velocity = [kick, -kick, kick];
    }
    for particle in negative.mpm_mut().particles_mut() {
        particle.velocity = [-kick, kick, -kick];
    }
    let start = box_centre();
    let mut positive_excursion = 0.0_f64;
    let mut negative_excursion = 0.0_f64;
    let mut worst_ledger = 0.0_f64;
    let mut worst_absolute = 0.0_f64;
    for _ in 0..steps {
        let up = positive.step().unwrap();
        let down = negative.step().unwrap();
        let gain = up
            .body_coupling_gain
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let residual = up
            .ledger_residual
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        worst_absolute = worst_absolute.max(residual);
        // Once the impulse decays below ~1e-12 kg·m/s the fluid momentum sum
        // itself round-trips at 1e-23, so only compare the relative closure
        // while the exchange is still well above that floor.
        if gain > 1.0e-12 {
            worst_ledger = worst_ledger
                .max(up.ledger_relative)
                .max(down.ledger_relative);
        }
        let delta = [
            positive.centroid()[0] - start[0],
            positive.centroid()[1] - start[1],
            positive.centroid()[2] - start[2],
        ];
        positive_excursion =
            positive_excursion.max(delta.iter().map(|v| v.abs()).fold(0.0, f64::max));
        let delta = [
            negative.centroid()[0] - start[0],
            negative.centroid()[1] - start[1],
            negative.centroid()[2] - start[2],
        ];
        negative_excursion =
            negative_excursion.max(delta.iter().map(|v| v.abs()).fold(0.0, f64::max));
    }
    let up_velocity = mean_velocity(&positive);
    let down_velocity = mean_velocity(&negative);
    let up_speed = up_velocity.iter().map(|v| v * v).sum::<f64>().sqrt();
    let down_speed = down_velocity.iter().map(|v| v * v).sum::<f64>().sqrt();
    let relaxation = positive.relaxation_time();
    println!(
        "3D neutral buoyancy: {steps} steps, 3D kick |v₀| = {initial_speed:e} m/s, τ = {relaxation:.3e} s"
    );
    println!("  excursion +kick = {positive_excursion:.3e} m, final |v| = {up_speed:.3e} m/s");
    println!("  excursion −kick = {negative_excursion:.3e} m, final |v| = {down_speed:.3e} m/s");
    println!(
        "  worst ledger residual = {worst_ledger:.3e} (relative, while |Δp| > 1e-12), worst absolute = {worst_absolute:.3e} kg·m/s"
    );
    assert!(up_speed < 1.0e-8, "final speed {up_speed:e}");
    assert!(down_speed < 1.0e-8, "final speed {down_speed:e}");
    assert!(
        positive_excursion <= initial_speed * relaxation,
        "excursion {positive_excursion:e} exceeds v₀τ = {:e}",
        initial_speed * relaxation
    );
    assert!(
        negative_excursion <= initial_speed * relaxation,
        "excursion {negative_excursion:e} exceeds v₀τ = {:e}",
        initial_speed * relaxation
    );
    assert!(
        worst_ledger < 1.0e-10,
        "worst ledger residual {worst_ledger:e}"
    );
    assert!(
        worst_absolute < 1.0e-20,
        "worst absolute ledger residual {worst_absolute:e}"
    );
    assert!(
        worst_distortion(&positive) < 1.0e-4,
        "sphere deformed by {:e}",
        worst_distortion(&positive)
    );
}

#[test]
fn sphere_matches_2d_reference_terminal_velocity() {
    // Reference: the 2D-ish block settling test in `coupling.rs`.
    let body_density = 2000.0;
    let steps = 100;
    let mut reference = {
        let geometry = Grid3D::cube(1.0, 20).unwrap();
        let material = NeoHookean::from_youngs(1.0e5, 0.3, body_density).unwrap();
        let side = sphere_volume(EFFECTIVE_RADIUS).cbrt();
        let half = 0.5 * side;
        let particles = block(
            [0.5 - half, 0.5 - half, 0.5 - half],
            [0.5 + half, 0.5 + half, 0.5 + half],
            0.5 * side,
            body_density,
        )
        .unwrap();
        let config = CouplingConfig::new(DT, FLUID_DENSITY, DYNAMIC_VISCOSITY, EFFECTIVE_RADIUS)
            .with_gravity([0.0, 0.0, -GRAVITY])
            .with_drag(DragModel::SchillerNaumann);
        Coupling::new(geometry, material, particles, config).unwrap()
    };
    let mut sphere = sphere_pair(body_density);
    let mut reference_samples = Vec::new();
    let mut sphere_samples = Vec::new();
    for step in 1..=steps {
        reference.step().unwrap();
        sphere.step().unwrap();
        if step > steps - 30 {
            reference_samples.push(mean_velocity(&reference)[2]);
            sphere_samples.push(mean_velocity(&sphere)[2]);
        }
    }
    let reference_speed = -reference_samples.iter().sum::<f64>() / reference_samples.len() as f64;
    let sphere_speed = -sphere_samples.iter().sum::<f64>() / sphere_samples.len() as f64;
    let difference = (sphere_speed - reference_speed).abs() / reference_speed;
    let delta_rho = body_density - FLUID_DENSITY;
    let stokes = 2.0 * delta_rho * GRAVITY * EFFECTIVE_RADIUS.powi(2) / (9.0 * DYNAMIC_VISCOSITY);
    let reynolds = reynolds(sphere_speed);
    let schiller = 1.0 + 0.15 * reynolds.powf(0.687);
    let corrected = stokes / schiller;
    println!(
        "3D vs 2D-ish terminal velocity: sphere {sphere_speed:.6e} m/s, block {reference_speed:.6e} m/s, difference {:.3}%",
        100.0 * difference
    );
    println!("  Stokes {stokes:.6e} m/s, Re {reynolds:.3e}, Schiller–Naumann factor {schiller:.6}");
    println!(
        "  Schiller–Naumann v_t {corrected:.6e} m/s; sphere error {:.2}%, block error {:.2}%",
        100.0 * (sphere_speed - corrected).abs() / corrected,
        100.0 * (reference_speed - corrected).abs() / corrected
    );
    assert!(
        difference < 0.05,
        "3D sphere {sphere_speed:e} and 2D-ish block {reference_speed:e} differ by {:.2}%",
        100.0 * difference
    );
}
