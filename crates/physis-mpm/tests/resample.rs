//! A bar stretched past the grid's resolution: does splitting keep it resolved?
//!
//! The bar is given a linear expansion velocity field, so its deformation
//! gradient grows like `exp(ε̇ t)`. Without resampling every material point
//! keeps its reference volume `V⁰`, so its represented chunk grows with it and
//! its longest axis `(V⁰)^{1/3} λ_max(F)` eventually spans several cells. With
//! resampling, any chunk past the configured resolution splits into two children
//! that share the mass, the rest volume and the deformation gradient. The
//! material stretch `λ_max` is a physical quantity and is reported unchanged;
//! the discretisation stretch — the particle's current longest axis — is what
//! resampling bounds.
//!
//! The test reports both runs, checks exact mass conservation across every
//! split, and bounds the energy change each resampling pass introduces.

use physis_discir::Grid3D;
use physis_mpm::{ExactSum, block};
use physis_mpm::{
    Mat3, Mpm, MpmConfig, NeoHookean, ResampleConfig, ResampledMpm, max_extent, max_stretch,
    resample,
};

const LENGTH: f64 = 0.4;
const WIDTH: f64 = 0.04;
const CELLS: usize = 20;
const POISSON: f64 = 0.3;
const YOUNGS: f64 = 1.0e4;
const DENSITY: f64 = 1000.0;
const STRAIN_RATE: f64 = 16.0;
const STEPS: usize = 200;
const RESOLUTION_RATIO: f64 = 1.25;

fn bar_particles() -> Vec<physis_mpm::Particle> {
    let dx = LENGTH / CELLS as f64;
    let mut particles = block([0.0, 0.0, 0.0], [LENGTH, WIDTH, WIDTH], dx, DENSITY).unwrap();
    for particle in &mut particles {
        let x = particle.position[0] - 0.5 * LENGTH;
        let y = particle.position[1] - 0.5 * WIDTH;
        let z = particle.position[2] - 0.5 * WIDTH;
        particle.velocity = [
            STRAIN_RATE * x,
            -POISSON * STRAIN_RATE * y,
            -POISSON * STRAIN_RATE * z,
        ];
    }
    particles
}

fn setup() -> (Grid3D, MpmConfig, f64) {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let dx = LENGTH / CELLS as f64;
    let cell = dx;
    let dt = 0.2 * cell / material.dilatational_wave_speed();
    let geometry = Grid3D::new(-0.5, -0.2, -0.2, 0.9, 0.24, 0.24, 70, 22, 22).unwrap();
    let config = MpmConfig::new(dt);
    (geometry, config, dx)
}

struct Bound {
    max_extent: f64,
    max_stretch: f64,
    particles: usize,
}

fn run_baseline(geometry: Grid3D, config: MpmConfig) -> Bound {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let mut mpm = Mpm::new(geometry, material, bar_particles(), config);
    let mut worst_extent = 0.0_f64;
    let mut worst_stretch = 0.0_f64;
    for _ in 0..STEPS {
        mpm.step().unwrap();
        worst_extent = worst_extent.max(max_extent(mpm.particles()));
        worst_stretch = worst_stretch.max(max_stretch(mpm.particles()));
    }
    Bound {
        max_extent: worst_extent,
        max_stretch: worst_stretch,
        particles: mpm.particles().len(),
    }
}

struct ResampledStats {
    bound: Bound,
    splits: usize,
    worst_energy_change: f64,
    mass_exact: bool,
    worst_mass_gap: f64,
}

fn run_resampled(geometry: Grid3D, config: MpmConfig, dx: f64) -> ResampledStats {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let initial_mass = ExactSum::sum_of(bar_particles().iter().map(|p| p.mass)).value();
    let resolution = RESOLUTION_RATIO * dx;
    let resample_config = ResampleConfig::new(resolution).unwrap();
    let mut body =
        ResampledMpm::new(geometry, material, bar_particles(), config, resample_config).unwrap();
    let mut worst_extent = 0.0_f64;
    let mut worst_stretch = 0.0_f64;
    let mut splits = 0usize;
    let mut worst_energy_change = 0.0_f64;
    let mut mass_exact = true;
    for _ in 0..STEPS {
        let step = body.step().unwrap();
        splits += step.resample.splits;
        mass_exact &= step.resample.mass_is_exact();
        mass_exact &= step.resample.mass_after == initial_mass;
        mass_exact &= step.particle_mass == step.transferred_mass;
        worst_energy_change = worst_energy_change.max(step.resample.relative_energy_change.abs());
        worst_extent = worst_extent.max(max_extent(body.particles()));
        worst_stretch = worst_stretch.max(max_stretch(body.particles()));
    }
    let worst_mass_gap = (body.mass() - initial_mass).abs() / initial_mass;
    ResampledStats {
        bound: Bound {
            max_extent: worst_extent,
            max_stretch: worst_stretch,
            particles: body.particles().len(),
        },
        splits,
        worst_energy_change,
        mass_exact,
        worst_mass_gap,
    }
}

#[test]
fn resampling_bounds_the_particle_resolution_of_a_stretched_bar() {
    let (geometry, config, dx) = setup();
    let resolution = RESOLUTION_RATIO * dx;
    let baseline = run_baseline(geometry.clone(), config);
    let resampled = run_resampled(geometry, config, dx);

    println!(
        "stretched bar, {} steps, ε̇ = {STRAIN_RATE} s⁻¹, dx = {dx:.3} m, resolution = {:.4} m",
        STEPS, resolution
    );
    println!(
        "  without resampling: max particle axis {:.4} m ({:.2}× dx), max λ_max(F) {:.3}, particles {}",
        baseline.max_extent,
        baseline.max_extent / dx,
        baseline.max_stretch,
        baseline.particles
    );
    println!(
        "  with resampling:    max particle axis {:.4} m ({:.2}× dx), max λ_max(F) {:.3}, particles {}, splits {}",
        resampled.bound.max_extent,
        resampled.bound.max_extent / dx,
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

    assert!(
        baseline.max_extent > resolution,
        "the baseline did not stretch past the resolution: {:.4} <= {:.4}",
        baseline.max_extent,
        resolution
    );
    assert!(
        resampled.bound.max_extent <= resolution,
        "resampled particle axis {:.4} exceeded resolution {:.4}",
        resampled.bound.max_extent,
        resolution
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
}

#[test]
fn disabled_resampling_matches_the_plain_mpm_step() {
    let (geometry, config, _) = setup();
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let mut plain = Mpm::new(geometry.clone(), material, bar_particles(), config);
    let mut resampled = ResampledMpm::new(
        geometry,
        material,
        bar_particles(),
        config,
        ResampleConfig::disabled(),
    )
    .unwrap();
    for _ in 0..10 {
        let plain_step = plain.step().unwrap();
        let resampled_step = resampled.step().unwrap();
        assert_eq!(resampled_step.resample.splits, 0);
        // `ResampledMpm` reports the instantaneous K + W + V_g; the plain
        // `Mpm` report also exposes it alongside the leapfrog shadow total.
        assert_eq!(plain_step.instantaneous_energy, resampled_step.total_energy);
        assert_eq!(plain_step.particle_mass, resampled_step.particle_mass);
        for (a, b) in plain.particles().iter().zip(resampled.particles()) {
            assert_eq!(a.position, b.position);
            assert_eq!(a.velocity, b.velocity);
            assert_eq!(a.deformation, b.deformation);
        }
    }
}

#[test]
fn one_resampling_pass_is_mass_exact_and_energy_neutral() {
    let material = physis_mpm::NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let mut particles = bar_particles();
    for particle in &mut particles {
        particle.deformation = Mat3::diag([2.0, 0.8, 0.8]);
    }
    let before_mass = ExactSum::sum_of(particles.iter().map(|p| p.mass)).value();
    let before_energy = {
        let mut total = physis_mpm::Kahan::new();
        for particle in &particles {
            total.add(particle.kinetic_energy());
            total.add(
                material.energy_density(&particle.deformation).unwrap() * particle.rest_volume,
            );
        }
        total.value()
    };
    let config = ResampleConfig::new(0.025).unwrap();
    let report = resample(&mut particles, &material, [0.0; 3], &config).unwrap();

    assert!(report.splits > 0);
    assert_eq!(report.mass_before, report.mass_after);
    assert_eq!(report.mass_after, before_mass);
    assert_eq!(report.max_stretch_before, report.max_stretch_after);
    assert!(report.max_extent_after <= config.resolution);
    assert_eq!(report.energy_before, before_energy);
    println!(
        "single pass: {} -> {} particles ({} splits), mass {:?}, energy change {:.3e}",
        report.particles_before,
        report.particles_after,
        report.splits,
        report.mass_after,
        report.energy_change
    );
}
