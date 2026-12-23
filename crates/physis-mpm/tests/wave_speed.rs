//! Extensional wave speed in a slender bar against `sqrt(E/ρ)`.
//!
//! The bar is released in its first axial eigenmode, `u_x = A cos(πx/L)`, whose
//! free ends carry zero strain. With lateral surfaces free and the bar much
//! thinner than the wavelength, the mode propagates at the Young's-modulus
//! speed `c = sqrt(E/ρ)` rather than the dilatational speed
//! `sqrt((λ+2μ)/ρ)`; with `ν = 0.35` the two differ by 26 %, so the measurement
//! discriminates between them. The period is read from zero crossings of the
//! modal coordinate `q(t) = Σ m (x - x₀) cos(πx₀/L)`, interpolated to the
//! crossing time.
//!
//! The background grid is padded by three cells around the body, so no particle
//! stencil is clamped against a wall.

use physis_discir::Grid3D;
use physis_mpm::{Mat3, Mpm, MpmConfig, NeoHookean, block};

const LENGTH: f64 = 0.5;
const WIDTH: f64 = 0.04;
const CELLS: usize = 25;
const POISSON: f64 = 0.35;
const YOUNGS: f64 = 1.0e5;
const DENSITY: f64 = 1000.0;
const AMPLITUDE: f64 = 0.002;
const PADDING: usize = 3;

fn bar() -> (Mpm, Vec<f64>, Vec<f64>, f64) {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let dx = LENGTH / CELLS as f64;
    let pad = PADDING as f64 * dx;
    let across = (WIDTH / dx).round() as usize;
    let geometry = Grid3D::new(
        -pad,
        -pad,
        -pad,
        LENGTH + pad,
        WIDTH + pad,
        WIDTH + pad,
        CELLS + 2 * PADDING,
        across + 2 * PADDING,
        across + 2 * PADDING,
    )
    .unwrap();
    let mut particles = block([0.0, 0.0, 0.0], [LENGTH, WIDTH, WIDTH], dx, DENSITY).unwrap();
    let mut reference = Vec::with_capacity(particles.len());
    for particle in particles.iter_mut() {
        let phase = std::f64::consts::PI * particle.position[0] / LENGTH;
        let strain = -AMPLITUDE * std::f64::consts::PI / LENGTH * phase.sin();
        reference.push(particle.position[0]);
        particle.position[0] += AMPLITUDE * phase.cos();
        particle.deformation =
            Mat3::diag([1.0 + strain, 1.0 - POISSON * strain, 1.0 - POISSON * strain]);
    }
    let weights = reference
        .iter()
        .map(|x| (std::f64::consts::PI * x / LENGTH).cos())
        .collect();
    let dt = 0.2 * dx / material.dilatational_wave_speed();
    let config = MpmConfig::new(dt);
    (
        Mpm::new(geometry, material, particles, config),
        reference,
        weights,
        dt,
    )
}

#[test]
fn axial_wave_speed_matches_the_bar_speed() {
    let (mut mpm, reference, weights, dt) = bar();
    let norm: f64 = weights
        .iter()
        .map(|w| w * w)
        .sum::<f64>()
        .max(f64::MIN_POSITIVE);
    // 1.25 analytic periods: five zero crossings of the modal coordinate.
    let steps = (0.25 / dt) as usize;

    let mut times = Vec::with_capacity(steps);
    let mut modal = Vec::with_capacity(steps);
    for step in 0..steps {
        let q: f64 = mpm
            .particles()
            .iter()
            .zip(&reference)
            .zip(&weights)
            .map(|((particle, x0), weight)| (particle.position[0] - x0) * weight)
            .sum::<f64>()
            / norm;
        times.push(step as f64 * dt);
        modal.push(q);
        mpm.step().unwrap();
    }

    let mut crossings = Vec::new();
    for index in 1..modal.len() {
        let (previous, current) = (modal[index - 1], modal[index]);
        if previous == 0.0 || previous.signum() != current.signum() {
            let fraction = previous / (previous - current);
            crossings.push(times[index - 1] + fraction * dt);
        }
    }
    assert!(
        crossings.len() >= 5,
        "only {} zero crossings - the mode is not oscillating",
        crossings.len()
    );
    let half_periods: Vec<f64> = crossings.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let half_period = half_periods.iter().sum::<f64>() / half_periods.len() as f64;
    let period = 2.0 * half_period;

    let measured = 2.0 * LENGTH / period;
    let material = mpm.material();
    let expected = material.bar_wave_speed();
    let dilatational = material.dilatational_wave_speed();
    let relative = (measured - expected) / expected;
    println!(
        "bar: E = {YOUNGS:e} Pa, ρ = {DENSITY} kg/m³, ν = {POISSON}, dx = {:.4} m, dt = {dt:.4e} s",
        LENGTH / CELLS as f64
    );
    println!(
        "  period {period:.6} s over {} half periods, {} steps",
        half_periods.len(),
        steps
    );
    println!(
        "  measured c = {measured:.4} m/s, sqrt(E/ρ) = {expected:.4} m/s, relative error = {relative:+.4}"
    );
    println!(
        "  (dilatational sqrt((λ+2μ)/ρ) = {dilatational:.4} m/s would be {:.1}% away)",
        100.0 * (dilatational - expected) / expected
    );

    assert!(
        relative.abs() < 0.05,
        "measured bar speed {measured:.4} m/s differs from sqrt(E/ρ) = {expected:.4} m/s by {:.2}%",
        100.0 * relative.abs()
    );
    // The measurement must also be able to tell the two speeds apart.
    assert!(dilatational / expected > 1.2);
}
