//! Two-way coupling to the incompressible flow: settling, neutral buoyancy
//! and the momentum ledger.
//!
//! The body is a compact cluster of material points with total volume `V` and
//! density `ρ_p`, represented by a sphere of matched effective radius
//! `a = (3V/4π)^(1/3)`. The flow is periodic on the same `Grid3D`, at rest
//! initially and periodic-exact for the pressure projection. The exchange is the
//! Stokes traction of the boundary layer, `F = -6πμa (v - u)`, and its reaction
//! is spread to the fluid faces with the transpose interpolation.

use physis_discir::Grid3D;
use physis_mpm::coupling::{Coupling, CouplingConfig, DragModel};
use physis_mpm::{NeoHookean, block};

const FLUID_DENSITY: f64 = 1000.0;
const DYNAMIC_VISCOSITY: f64 = 0.5;
const EFFECTIVE_RADIUS: f64 = 1.0e-3;
const GRAVITY: f64 = 9.81;
const DT: f64 = 2.0e-3;

fn sphere_volume(radius: f64) -> f64 {
    4.0 * std::f64::consts::PI * radius.powi(3) / 3.0
}

/// A compact cluster whose total volume is that of the matched sphere.
fn body(density: f64) -> Vec<physis_mpm::Particle> {
    let side = sphere_volume(EFFECTIVE_RADIUS).cbrt();
    let half = 0.5 * side;
    let centre = [0.5, 0.5, 0.5];
    block(
        [centre[0] - half, centre[1] - half, centre[2] - half],
        [centre[0] + half, centre[1] + half, centre[2] + half],
        0.5 * side,
        density,
    )
    .unwrap()
}

fn pair(density: f64, initial_vertical_velocity: f64) -> Coupling {
    let geometry = Grid3D::cube(1.0, 20).unwrap();
    let material = NeoHookean::from_youngs(1.0e5, 0.3, density).unwrap();
    let particles = body(density);
    let config = CouplingConfig::new(DT, FLUID_DENSITY, DYNAMIC_VISCOSITY, EFFECTIVE_RADIUS)
        .with_gravity([0.0, 0.0, -GRAVITY])
        .with_drag(DragModel::SchillerNaumann);
    let mut coupling = Coupling::new(geometry, material, particles, config).unwrap();
    for particle in coupling.mpm_mut().particles_mut() {
        particle.velocity[2] = initial_vertical_velocity;
    }
    coupling
}

fn mean_vertical_velocity(coupling: &Coupling) -> f64 {
    let mut total = 0.0;
    let mut mass = 0.0;
    for particle in coupling.mpm().particles() {
        total += particle.mass * particle.velocity[2];
        mass += particle.mass;
    }
    total / mass
}

/// `Re = ρ_f |v| 2a / μ`.
fn reynolds(velocity: f64) -> f64 {
    FLUID_DENSITY * velocity.abs() * 2.0 * EFFECTIVE_RADIUS / DYNAMIC_VISCOSITY
}

#[test]
fn settling_terminal_velocity_matches_stokes() {
    let body_density = 2000.0;
    let mut coupling = pair(body_density, 0.0);
    let steps = 150;
    let mut samples = Vec::new();
    for _ in 0..steps {
        coupling.step().unwrap();
        if coupling.steps() > steps - 30 {
            samples.push(mean_vertical_velocity(&coupling));
        }
    }
    // The body falls along -z; report the downward terminal speed.
    let measured_signed: f64 = samples.iter().sum::<f64>() / samples.len() as f64;
    let measured = -measured_signed;

    // Stokes terminal velocity of a sphere with the matched effective radius.
    let delta_rho = body_density - FLUID_DENSITY;
    let analytic = 2.0 * delta_rho * GRAVITY * EFFECTIVE_RADIUS.powi(2) / (9.0 * DYNAMIC_VISCOSITY);
    let relative = (measured - analytic).abs() / analytic;
    let reynolds = reynolds(measured);
    let schiller = 1.0 + 0.15 * reynolds.powf(0.687);
    let corrected = analytic / schiller;

    println!(
        "settling: {steps} steps of {DT:e} s, body ρ = {body_density} kg/m³, a = {EFFECTIVE_RADIUS:e} m"
    );
    println!("  measured terminal velocity = {measured:.6e} m/s");
    println!(
        "  Stokes v_t                 = {analytic:.6e} m/s (relative error {:.3}%)",
        100.0 * relative
    );
    println!(
        "  Re                         = {reynolds:.3e} (Schiller–Naumann factor {schiller:.6})"
    );
    println!(
        "  boundary-layer strain rate = {:.3e} 1/s",
        coupling.boundary_layer_strain_rate(measured)
    );
    println!("  corrected v_t              = {corrected:.6e} m/s");
    println!(
        "  worst ledger residual      = {:.3e} (relative), worst |div v| = {:.3e}",
        coupling.worst_ledger_relative(),
        coupling.flow().max_divergence()
    );
    println!(
        "  vertical drift of the body = {:.6e} m (downward positive)",
        -coupling.centroid()[2] + 0.5
    );
    assert!(
        relative < 0.10,
        "terminal velocity {measured:e} differs from Stokes {analytic:e} by {:.2}%",
        100.0 * relative
    );
    assert!(
        reynolds < 0.1,
        "Re = {reynolds:e} is outside the Stokes regime"
    );
    assert_eq!(coupling.steps(), steps);
}

#[test]
fn equal_densities_neither_rise_nor_sink() {
    let body_density = FLUID_DENSITY;
    let steps = 150;
    let initial_speed = 1.0e-3;
    let mut up = pair(body_density, initial_speed);
    let mut down = pair(body_density, -initial_speed);
    let up_start = up.centroid()[2];
    let down_start = down.centroid()[2];
    let mut up_excursion: f64 = 0.0;
    let mut down_excursion: f64 = 0.0;
    for _ in 0..steps {
        up.step().unwrap();
        down.step().unwrap();
        up_excursion = up_excursion.max((up.centroid()[2] - up_start).abs());
        down_excursion = down_excursion.max((down.centroid()[2] - down_start).abs());
    }
    let up_drift = up.centroid()[2] - up_start;
    let down_drift = down.centroid()[2] - down_start;
    let up_speed = mean_vertical_velocity(&up);
    let down_speed = mean_vertical_velocity(&down);
    println!(
        "neutral buoyancy: {steps} steps, ρ_p = ρ_f = {body_density} kg/m³, initial |v_z| = {initial_speed:e} m/s"
    );
    println!(
        "  drift up   = {up_drift:+.6e} m, excursion {up_excursion:.3e} m, final v = {up_speed:+.3e} m/s"
    );
    println!(
        "  drift down = {down_drift:+.6e} m, excursion {down_excursion:.3e} m, final v = {down_speed:+.3e} m/s"
    );
    println!(
        "  continuous relaxation distance v₀τ = {:.6e} m (upper bound; τ = {:.3e} s)",
        initial_speed * up.relaxation_time(),
        up.relaxation_time()
    );
    // The initial kick is stopped by drag; nothing propels the body further.
    assert!(
        up_drift.abs() < 0.01 * EFFECTIVE_RADIUS,
        "up drift {up_drift:e}"
    );
    assert!(
        down_drift.abs() < 0.01 * EFFECTIVE_RADIUS,
        "down drift {down_drift:e}"
    );
    assert!(up_speed.abs() < 1.0e-8, "up final speed {up_speed:e}");
    assert!(down_speed.abs() < 1.0e-8, "down final speed {down_speed:e}");
    // Symmetry: the two kicks produce opposite, equal displacements.
    assert!(
        (up_drift + down_drift).abs() < 1.0e-9,
        "asymmetry {up_drift:e} {down_drift:e}"
    );
    assert!(up_excursion <= 2.0 * initial_speed * up.relaxation_time());
    assert!(down_excursion <= 2.0 * initial_speed * down.relaxation_time());
}

#[test]
fn momentum_ledger_closes_every_step() {
    let mut coupling = pair(2000.0, 0.0);
    let mut worst = 0.0_f64;
    let mut worst_divergence = 0.0_f64;
    for _ in 0..80 {
        let step = coupling.step().unwrap();
        worst = worst.max(step.ledger_relative);
        worst_divergence = worst_divergence.max(step.max_divergence);
        let residual_norm = step
            .ledger_residual
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        let gain_norm = step
            .body_coupling_gain
            .iter()
            .map(|value| value * value)
            .sum::<f64>()
            .sqrt();
        if step.step.is_multiple_of(20) {
            println!(
                "ledger step {:3}: |Δp_body| = {:.3e}, |Δp_fluid| = {:.3e}, residual = {:.3e} ({:.2e} relative)",
                step.step,
                gain_norm,
                step.fluid_gain
                    .iter()
                    .map(|value| value * value)
                    .sum::<f64>()
                    .sqrt(),
                residual_norm,
                step.ledger_relative
            );
        }
    }
    println!(
        "momentum ledger: worst relative residual = {worst:.3e}, worst |div v| = {worst_divergence:.3e}"
    );
    assert!(worst < 1.0e-10, "worst ledger residual {worst:e}");
    assert!(
        worst_divergence < 1.0e-8,
        "worst divergence {worst_divergence:e}"
    );
}

/// The fluid receives the drag reaction after the body has moved, so a body
/// about one cell wide, stepped at the viscous limit, is where an overshoot
/// would grow. The flow's own step limit keeps the exchange decaying.
#[test]
fn a_moving_body_never_gains_speed_from_still_fluid() {
    let (length, cells) = (0.016, 16_usize);
    let dx = length / cells as f64;
    let (viscosity, density) = (1.0, 1000.0);
    for (rho, side) in [(2000.0, 0.6), (2000.0, 1.0), (2.0e4, 0.3), (1.0e6, 1.0)] {
        let width = side * dx;
        let low = 0.5 * (length - width);
        let radius = width * (3.0 / (4.0 * std::f64::consts::PI)).cbrt();
        let mut coupling = Coupling::new(
            Grid3D::cube(length, cells).unwrap(),
            NeoHookean::from_youngs(rho, 0.3, rho).unwrap(),
            block([low; 3], [low + width; 3], 0.25 * width, rho).unwrap(),
            CouplingConfig::new(
                0.99 * dx * dx * density / viscosity / 6.0,
                density,
                viscosity,
                radius,
            ),
        )
        .unwrap();
        for particle in coupling.body_mut().particles_mut() {
            particle.velocity = [0.01, 0.0, 0.0];
        }
        let mut speed = 0.01;
        for step in 0..60 {
            coupling.step().unwrap();
            let now = coupling.momentum()[0] / coupling.mass();
            assert!(
                now > 0.0 && now < speed,
                "rho {rho} side {side} step {step}: {speed:e} -> {now:e}"
            );
            speed = now;
        }
    }
}
