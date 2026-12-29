//! Resampling resolution in three dimensions: a stretched 3D elastic bar.
//!
//! The bar runs along `z` (the same geometry as `tests/material_3d.rs`) and is
//! given a linear uniaxial expansion velocity field with lateral Poisson
//! contraction, so its 3D deformation gradient grows like
//! `diag(e^{-ν ε̇ t}, e^{-ν ε̇ t}, e^{ε̇ t})`. Without resampling each material
//! point keeps its reference volume `V⁰` and its current longest axis
//! `(V⁰)^{1/3} λ_max(F)` grows past the resolution `1.25 dx`. With resampling
//! the over-resolved particles split, and the discretisation stretch is bounded
//! while the physical stretch `λ_max(F)` is reported unchanged.
//!
//! The bar is kept purely elastic (no plasticity or damage) so the kinetic and
//! elastic energy ledger has no dissipation term to account for and any energy
//! change from a resampling pass is isolated. The stiffness is `E = 1e4 Pa`, as
//! in the 2D resampling test, so the bar stretches past `1.25 dx` within the
//! run. Every split halves mass and rest volume exactly, so the total mass is
//! checked to be bit-identical.

use physis_discir::Grid3D;
use physis_mpm::{
    ExactSum, Mat3, Mpm, MpmConfig, NeoHookean, Particle, ResampleConfig, ResampledMpm, block,
    max_extent, max_stretch, resample,
};

const LENGTH: f64 = 0.2;
const WIDTH: f64 = 0.06;
const DX: f64 = 0.02;
const PADDING: usize = 3;
const POISSON: f64 = 0.3;
const YOUNGS: f64 = 1.0e4;
const DENSITY: f64 = 1000.0;
const STRAIN_RATE: f64 = 16.0;
const STEPS: usize = 200;
const RESOLUTION_RATIO: f64 = 1.25;

/// A bar running along `z` (the long axis is `z`; `x` and `y` are equal), with
/// extra headroom in `z` for the stretched bar to stay inside the grid.
fn z_bar_grid() -> Grid3D {
    let pad = PADDING as f64 * DX;
    let across = (WIDTH / DX).round() as usize;
    let cells = (LENGTH / DX).round() as usize;
    let z_cells = cells + 6 * PADDING;
    Grid3D::new(
        -pad,
        -pad,
        -pad,
        WIDTH + pad,
        WIDTH + pad,
        -pad + z_cells as f64 * DX,
        across + 2 * PADDING,
        across + 2 * PADDING,
        z_cells,
    )
    .unwrap()
}

fn bar_particles() -> Vec<Particle> {
    let mut particles = block([0.0, 0.0, 0.0], [WIDTH, WIDTH, LENGTH], DX, DENSITY).unwrap();
    let half_x = 0.5 * WIDTH;
    let half_y = 0.5 * WIDTH;
    let half_z = 0.5 * LENGTH;
    for particle in &mut particles {
        let x = particle.position[0] - half_x;
        let y = particle.position[1] - half_y;
        let z = particle.position[2] - half_z;
        particle.velocity = [
            -POISSON * STRAIN_RATE * x,
            -POISSON * STRAIN_RATE * y,
            STRAIN_RATE * z,
        ];
    }
    particles
}

fn setup() -> (Grid3D, MpmConfig, f64) {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let dt = 0.2 * DX / material.dilatational_wave_speed();
    (z_bar_grid(), MpmConfig::new(dt), DX)
}

struct Bound {
    max_extent: f64,
    max_stretch: f64,
    particles: usize,
    worst_total_energy_drift: f64,
}

fn initial_energy(geometry: &Grid3D, config: MpmConfig) -> f64 {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let mut mpm = Mpm::new(geometry.clone(), material, bar_particles(), config);
    mpm.prime().unwrap();
    // Match `ResampledMpm`'s instantaneous K + W + V_g total.
    mpm.instantaneous_energy()
}

fn run_baseline(geometry: Grid3D, config: MpmConfig, initial_energy: f64) -> Bound {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let mut mpm = Mpm::new(geometry, material, bar_particles(), config);
    let mut worst_extent = 0.0_f64;
    let mut worst_stretch = 0.0_f64;
    let mut worst_total_energy_drift = 0.0_f64;
    for _ in 0..STEPS {
        mpm.step().unwrap();
        worst_extent = worst_extent.max(max_extent(mpm.particles()));
        worst_stretch = worst_stretch.max(max_stretch(mpm.particles()));
        worst_total_energy_drift =
            worst_total_energy_drift.max((mpm.instantaneous_energy() - initial_energy).abs());
    }
    Bound {
        max_extent: worst_extent,
        max_stretch: worst_stretch,
        particles: mpm.particles().len(),
        worst_total_energy_drift,
    }
}

struct ResampledStats {
    bound: Bound,
    splits: usize,
    worst_energy_change: f64,
    worst_total_energy_drift: f64,
    mass_exact: bool,
    worst_mass_gap: f64,
}

fn run_resampled(geometry: Grid3D, config: MpmConfig, initial_energy: f64) -> ResampledStats {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let initial_mass = ExactSum::sum_of(bar_particles().iter().map(|p| p.mass)).value();
    let resolution = RESOLUTION_RATIO * DX;
    let resample_config = ResampleConfig::new(resolution).unwrap();
    let mut body =
        ResampledMpm::new(geometry, material, bar_particles(), config, resample_config).unwrap();
    let mut worst_extent = 0.0_f64;
    let mut worst_stretch = 0.0_f64;
    let mut splits = 0usize;
    let mut worst_energy_change = 0.0_f64;
    let mut worst_total_energy_drift = 0.0_f64;
    let mut mass_exact = true;
    for _ in 0..STEPS {
        let step = body.step().unwrap();
        splits += step.resample.splits;
        mass_exact &= step.resample.mass_is_exact();
        mass_exact &= step.resample.mass_after == initial_mass;
        mass_exact &= step.particle_mass == step.transferred_mass;
        worst_energy_change = worst_energy_change.max(step.resample.relative_energy_change.abs());
        worst_total_energy_drift =
            worst_total_energy_drift.max((step.total_energy - initial_energy).abs());
        worst_extent = worst_extent.max(max_extent(body.particles()));
        worst_stretch = worst_stretch.max(max_stretch(body.particles()));
    }
    let worst_mass_gap = (body.mass() - initial_mass).abs() / initial_mass;
    ResampledStats {
        bound: Bound {
            max_extent: worst_extent,
            max_stretch: worst_stretch,
            particles: body.particles().len(),
            worst_total_energy_drift,
        },
        splits,
        worst_energy_change,
        worst_total_energy_drift,
        mass_exact,
        worst_mass_gap,
    }
}

#[test]
fn resampling_bounds_the_particle_resolution_of_a_stretched_3d_bar() {
    let (geometry, config, _) = setup();
    let resolution = RESOLUTION_RATIO * DX;
    let initial_energy = initial_energy(&geometry, config);
    let baseline = run_baseline(geometry.clone(), config, initial_energy);
    let resampled = run_resampled(geometry, config, initial_energy);

    println!(
        "stretched 3D bar along z, {STEPS} steps, ε̇ = {STRAIN_RATE} s⁻¹, dx = {DX:.3} m, resolution = {:.4} m",
        resolution
    );
    println!(
        "  without resampling: max particle axis {:.4} m ({:.2}× dx), max λ_max(F) {:.3}, particles {}",
        baseline.max_extent,
        baseline.max_extent / DX,
        baseline.max_stretch,
        baseline.particles
    );
    println!(
        "  with resampling:    max particle axis {:.4} m ({:.2}× dx), max λ_max(F) {:.3}, particles {}, splits {}",
        resampled.bound.max_extent,
        resampled.bound.max_extent / DX,
        resampled.bound.max_stretch,
        resampled.bound.particles,
        resampled.splits
    );
    println!(
        "  mass: exact total {:.17e} kg, exact across all splits: {}, Kahan gap {:.3e}",
        ExactSum::sum_of(bar_particles().iter().map(|p| p.mass)).value(),
        resampled.mass_exact,
        resampled.worst_mass_gap
    );
    println!(
        "  resampling energy change: worst relative {:.3e}",
        resampled.worst_energy_change
    );
    println!(
        "  elastic total-energy drift over the run: baseline {:.3e} J, resampled {:.3e} J (initial {:.3e} J)",
        baseline.worst_total_energy_drift, resampled.worst_total_energy_drift, initial_energy
    );

    assert!(
        baseline.max_extent > resolution,
        "the baseline did not stretch past the resolution: {:.4} <= {:.4}",
        baseline.max_extent,
        resolution
    );
    assert!(baseline.max_stretch > RESOLUTION_RATIO);
    assert!(
        resampled.bound.max_extent <= resolution,
        "resampled particle axis {:.4} exceeded resolution {:.4}",
        resampled.bound.max_extent,
        resolution
    );
    assert!(
        (resampled.bound.max_stretch - baseline.max_stretch).abs() / baseline.max_stretch < 0.05,
        "resampling changed the physical stretch: {} vs {}",
        resampled.bound.max_stretch,
        baseline.max_stretch
    );
    assert!(resampled.splits > 0);
    assert!(resampled.mass_exact, "mass total changed across resampling");
    assert!(
        resampled.worst_mass_gap < 1e-15,
        "mass gap {:.3e}",
        resampled.worst_mass_gap
    );
    assert!(
        resampled.worst_energy_change < 1e-12,
        "resampling changed energy by {:.3e}",
        resampled.worst_energy_change
    );
    assert!(
        resampled.worst_total_energy_drift <= baseline.worst_total_energy_drift + 1e-12,
        "resampling increased total-energy drift: {:.3e} vs baseline {:.3e}",
        resampled.worst_total_energy_drift,
        baseline.worst_total_energy_drift
    );
}

#[test]
fn one_3d_resampling_pass_on_a_stretched_bar_is_mass_exact_and_energy_neutral() {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let mut particles = bar_particles();
    for particle in &mut particles {
        particle.deformation = Mat3::diag([0.8, 0.8, 2.0]);
    }
    let before_mass = ExactSum::sum_of(particles.iter().map(|p| p.mass)).value();
    let before_stretch = max_stretch(&particles);
    let mut before_energy = physis_mpm::Kahan::new();
    for particle in &particles {
        before_energy.add(particle.kinetic_energy());
        before_energy
            .add(material.energy_density(&particle.deformation).unwrap() * particle.rest_volume);
    }
    let config = ResampleConfig::new(RESOLUTION_RATIO * DX).unwrap();
    let report = resample(&mut particles, &material, [0.0; 3], &config).unwrap();

    println!(
        "single 3D pass: {} -> {} particles ({} splits), mass {:?}, energy change {:.3e}",
        report.particles_before,
        report.particles_after,
        report.splits,
        report.mass_after,
        report.energy_change
    );
    assert!(report.splits > 0);
    assert_eq!(report.mass_before, report.mass_after);
    assert_eq!(report.mass_after, before_mass);
    assert_eq!(report.max_stretch_before, before_stretch);
    assert_eq!(report.max_stretch_before, report.max_stretch_after);
    assert!(report.max_extent_after <= config.resolution);
    assert_eq!(report.energy_before, before_energy.value());
    assert_eq!(report.energy_change, 0.0);
}
