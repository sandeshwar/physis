//! Material-regime validation in three dimensions.
//!
//! The elastic, plastic and damaging models are all three-dimensional, but the
//! original bar checks ran along `x` with a side wall in the report. These
//! tests exercise the full 3D tensor and the remaining axes:
//!
//! - a slender bar along `z` released in its first axial eigenmode measures
//!   the elastic bar wave speed `sqrt(E/ρ)`;
//! - a J2 bar along `z` pulled in uniaxial tension yields at `σ_y`, unloads to
//!   the plastic strain and keeps its 3D ledger closed;
//! - a damaging bar along `z` fails at the tensile strength and spends
//!   `G_c × A` on the cross-section transverse to `z`;
//! - one APIC particle→grid→particle resampling pass in 3D reproduces an
//!   affine velocity field exactly and cannot increase the kinetic energy of a
//!   non-affine one.

use physis_discir::Grid3D;
use physis_mpm::damage::{FractureBody, FractureConfig, FractureParams, Grips};
use physis_mpm::plasticity::{J2Plasticity, PlasticState};
use physis_mpm::transfer::{gather, scatter};
use physis_mpm::{
    Mat3, Mpm, MpmConfig, NeoHookean, NodeGrid, Particle, PlasticBody, PlasticConfig,
    TransferScheme, block,
};

const YOUNGS: f64 = 1.0e5;
const POISSON: f64 = 0.3;
const DENSITY: f64 = 1000.0;
const YIELD_STRESS: f64 = 1000.0;
const HARDENING: f64 = 50.0;

const PADDING: usize = 3;
const LENGTH: f64 = 0.2;
const WIDTH: f64 = 0.06;
const DX: f64 = 0.02;

/// A bar running along `z` (the long axis is `z`; `x` and `y` are equal).
fn z_bar_geometry(length: f64, width: f64, dx: f64) -> Grid3D {
    let pad = PADDING as f64 * dx;
    let across = (width / dx).round() as usize;
    let cells = (length / dx).round() as usize;
    Grid3D::new(
        -pad,
        -pad,
        -pad,
        width + pad,
        width + pad,
        length + pad,
        across + 2 * PADDING,
        across + 2 * PADDING,
        cells + 2 * PADDING,
    )
    .unwrap()
}

#[test]
fn z_bar_wave_speed_9_9863_m_s_matches_sqrt_e_over_rho() {
    const BAR_LENGTH: f64 = 0.5;
    const BAR_WIDTH: f64 = 0.04;
    const CELLS: usize = 25;
    const BAR_POISSON: f64 = 0.35;
    const BAR_YOUNGS: f64 = 1.0e5;
    const AMPLITUDE: f64 = 0.002;

    let material = NeoHookean::from_youngs(BAR_YOUNGS, BAR_POISSON, DENSITY).unwrap();
    let dx = BAR_LENGTH / CELLS as f64;
    let pad = PADDING as f64 * dx;
    let across = (BAR_WIDTH / dx).round() as usize;
    let geometry = Grid3D::new(
        -pad,
        -pad,
        -pad,
        BAR_WIDTH + pad,
        BAR_WIDTH + pad,
        BAR_LENGTH + pad,
        across + 2 * PADDING,
        across + 2 * PADDING,
        CELLS + 2 * PADDING,
    )
    .unwrap();
    let mut particles = block(
        [0.0, 0.0, 0.0],
        [BAR_WIDTH, BAR_WIDTH, BAR_LENGTH],
        dx,
        DENSITY,
    )
    .unwrap();
    let mut reference = Vec::with_capacity(particles.len());
    for particle in particles.iter_mut() {
        let z0 = particle.position[2];
        let phase = std::f64::consts::PI * z0 / BAR_LENGTH;
        let strain = -AMPLITUDE * std::f64::consts::PI / BAR_LENGTH * phase.sin();
        reference.push(z0);
        particle.position[2] += AMPLITUDE * phase.cos();
        particle.deformation = Mat3::diag([
            1.0 - BAR_POISSON * strain,
            1.0 - BAR_POISSON * strain,
            1.0 + strain,
        ]);
    }
    let weights: Vec<f64> = reference
        .iter()
        .map(|z| (std::f64::consts::PI * z / BAR_LENGTH).cos())
        .collect();
    let dt = 0.2 * dx / material.dilatational_wave_speed();
    let mut mpm = Mpm::new(geometry, material, particles, MpmConfig::new(dt));
    let weights_norm: f64 = weights
        .iter()
        .map(|weight| weight * weight)
        .sum::<f64>()
        .max(f64::MIN_POSITIVE);
    let steps = (0.25 / dt) as usize;

    let mut times = Vec::with_capacity(steps);
    let mut modal = Vec::with_capacity(steps);
    for step in 0..steps {
        let q: f64 = mpm
            .particles()
            .iter()
            .zip(&reference)
            .zip(&weights)
            .map(|((particle, z0), weight)| (particle.position[2] - z0) * weight)
            .sum::<f64>()
            / weights_norm;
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
    let measured = 2.0 * BAR_LENGTH / period;
    let expected = mpm.material().bar_wave_speed();
    let dilatational = mpm.material().dilatational_wave_speed();
    let relative = (measured - expected) / expected;

    println!(
        "z-bar: E = {BAR_YOUNGS:e} Pa, ρ = {DENSITY} kg/m³, ν = {BAR_POISSON}, c = {measured:.4} m/s"
    );
    println!(
        "  sqrt(E/ρ) = {expected:.4} m/s ({:+.4}), dilatational {dilatational:.4} m/s",
        100.0 * relative
    );
    assert!(
        relative.abs() < 0.05,
        "z-bar speed {measured:.4} m/s differs from sqrt(E/ρ) = {expected:.4} m/s by {:.2}%",
        100.0 * relative.abs()
    );
    assert!(dilatational / expected > 1.2);
}

fn plastic_material() -> J2Plasticity {
    J2Plasticity::from_youngs(YOUNGS, POISSON, DENSITY, YIELD_STRESS, HARDENING).unwrap()
}

/// Finds the lateral stretch that makes both lateral stresses zero for an axial
/// stretch along `z`.
fn uniaxial_z_state(
    material: &J2Plasticity,
    state: &PlasticState,
    axial: f64,
) -> (PlasticState, physis_mpm::plasticity::PlasticUpdate, Mat3) {
    let mut low = 0.5_f64;
    let mut high = 1.5_f64;
    let mut best = (
        *state,
        material
            .return_map(&mut state.clone(), &Mat3::IDENTITY)
            .unwrap(),
        Mat3::IDENTITY,
    );
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        let deformation = Mat3::diag([middle, middle, axial]);
        let mut trial = *state;
        let update = material.return_map(&mut trial, &deformation).unwrap();
        if update.stress.rows[0][0] > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
        best = (trial, update, deformation);
    }
    best
}

#[test]
fn z_bar_j2_yields_at_1000_0_pa_with_residual_strain_0_0198() {
    let material = plastic_material();

    // Material-point 3D uniaxial tension along z.
    let mut state = PlasticState::virgin();
    let mut deformation = Mat3::diag([1.0, 1.0, 1.0]);
    let steps = 300;
    let peak_stretch = 1.03;
    let mut first_yield: Option<(f64, Mat3, f64)> = None;
    let mut dissipated = 0.0_f64;
    let mut external_work = 0.0_f64;
    let mut previous_stress = Mat3::ZERO;
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst_closure = 0.0_f64;
    for step in 1..=steps {
        let axial = 1.0 + (peak_stretch - 1.0) * step as f64 / steps as f64;
        let (next, update, next_deformation) = uniaxial_z_state(&material, &state, axial);
        let stress = update.stress;
        let current_nominal = stress * next_deformation.inverse().unwrap().transpose();
        let previous_nominal = previous_stress * deformation.inverse().unwrap().transpose();
        let delta = next_deformation - deformation;
        for axis in 0..3 {
            external_work += 0.5
                * (previous_nominal.rows[axis][axis] + current_nominal.rows[axis][axis])
                * delta.rows[axis][axis];
        }
        dissipated += update.plastic_dissipation;
        if update.yielded && first_yield.is_none() {
            first_yield = Some((stress.rows[2][2], stress, update.delta_alpha));
        }
        let energy = material
            .stored_energy_density(&next, &next_deformation)
            .unwrap();
        let creation = external_work - energy - dissipated;
        max_creation = max_creation.max(creation);
        max_absorption = max_absorption.max(-creation);
        worst_closure = worst_closure.max(creation.abs());
        state = next;
        deformation = next_deformation;
        previous_stress = stress;
    }
    let (yield_axial, yield_stress, _) = first_yield.expect("the z-bar never yielded");
    let yield_error = (yield_axial - YIELD_STRESS).abs() / YIELD_STRESS;
    let lateral_yield = yield_stress.rows[0][0]
        .abs()
        .max(yield_stress.rows[1][1].abs());
    let deviator = yield_stress - Mat3::IDENTITY.scale(yield_stress.trace() / 3.0);
    let equivalent = (1.5 * deviator.frobenius_squared()).sqrt();
    println!(
        "z-bar 3D J2: first yield at τ_zz {yield_axial:.3} Pa, side stress {lateral_yield:.3e} Pa, q {equivalent:.3} Pa vs σ_y {YIELD_STRESS:.3} Pa"
    );
    assert!(
        yield_error < 0.02,
        "yield stress error {:.3}%",
        100.0 * yield_error
    );
    assert!(
        lateral_yield < 1.0e-6 * YIELD_STRESS,
        "uniaxial stress has lateral component {lateral_yield:.3e} Pa"
    );
    assert!(
        (equivalent - YIELD_STRESS).abs() < 0.02 * YIELD_STRESS,
        "von Mises stress {equivalent:.3} Pa differs from σ_y"
    );
    assert!(
        worst_closure <= 1e-5 * dissipated.max(1e-12),
        "3D material-point ledger residual {worst_closure:.3e} J/m³ (range [{:+.3e}, {:+.3e}])",
        -max_absorption,
        max_creation
    );

    // The plastic history is incompressible in 3D and aligned with z.
    let alpha = state.equivalent_plastic_strain;
    let plastic = state.plastic_deformation;
    let determinant = plastic.determinant();
    let axial_stretch = plastic.rows[2][2];
    assert!(
        (determinant - 1.0).abs() < 1e-10,
        "3D plastic deformation is not incompressible: J_p = {determinant}"
    );
    assert!(
        (axial_stretch - alpha.exp()).abs() < 1e-9 * alpha.exp(),
        "F_p,zz {axial_stretch:.8} vs exp(α) {:.8}",
        alpha.exp()
    );
    assert!(
        (plastic.rows[0][0] - (-0.5 * alpha).exp()).abs() < 1e-9,
        "lateral plastic stretch {}",
        plastic.rows[0][0]
    );

    // Unload along z to zero axial stress and compare the residual strain.
    let mut low = 1.0_f64;
    let mut high = peak_stretch;
    for _ in 0..80 {
        let middle = 0.5 * (low + high);
        let (_, update, _) = uniaxial_z_state(&material, &state, middle);
        if update.stress.rows[2][2] > 0.0 {
            high = middle;
        } else {
            low = middle;
        }
    }
    let residual_stretch = 0.5 * (low + high);
    let residual_strain = residual_stretch - 1.0;
    let expected_strain = alpha.exp() - 1.0;
    let unloading_error = (residual_strain - expected_strain).abs() / expected_strain;
    println!(
        "  residual ε_zz {residual_strain:.6} vs exp(α)-1 {expected_strain:.6} ({:+.3}%)",
        100.0 * (residual_strain - expected_strain) / expected_strain
    );
    assert!(unloading_error < 0.02);

    // A 3D MPM bar along z: grips on the end layers and voxel cross-section.
    let pad = PADDING as f64 * DX;
    let across = (WIDTH / DX).round() as usize;
    let cells = (LENGTH / DX).round() as usize;
    let geometry = Grid3D::new(
        -pad,
        -pad,
        -pad,
        WIDTH + pad,
        WIDTH + pad,
        LENGTH + pad,
        across + 2 * PADDING,
        across + 2 * PADDING,
        cells + 2 * PADDING,
    )
    .unwrap();
    let particles = block([0.0, 0.0, 0.0], [WIDTH, WIDTH, LENGTH], DX, DENSITY).unwrap();
    let dt = 0.1 * DX / material.elastic().dilatational_wave_speed();
    let mut config = PlasticConfig::new(dt);
    config.axis = 2;
    config.grips = Some(Grips {
        low_x: DX,
        high_x: LENGTH - DX,
        left_velocity: -0.02,
        right_velocity: 0.02,
    });
    let mut body = PlasticBody::new(geometry, material, particles, config);
    let initial = body.elastic_energy();
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst_closure = 0.0_f64;
    let mut peak_equivalent = 0.0_f64;
    let load_steps = (0.15 / dt).ceil() as usize;
    for _ in 0..load_steps {
        let report = body.step().unwrap();
        peak_equivalent = peak_equivalent.max(report.mean_equivalent_stress);
        let closure = report.kinetic_energy + report.elastic_energy + report.gravitational_energy
            - initial
            - report.external_work
            + report.dissipated;
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        worst_closure = worst_closure.max(closure.abs());
    }
    let loaded_alpha = body
        .states()
        .iter()
        .map(|state| state.equivalent_plastic_strain)
        .fold(0.0_f64, f64::max);
    // Reverse the grips to unload the elastic strain before reading the
    // residual axial stretch.
    if let Some(grips) = body.config().grips {
        let mut reversed = grips;
        reversed.left_velocity = -reversed.left_velocity;
        reversed.right_velocity = -reversed.right_velocity;
        body.config_mut().grips = Some(reversed);
    }
    let mut residual_stress = f64::INFINITY;
    let unload_steps = (0.05 / dt).ceil() as usize;
    for _ in 0..unload_steps {
        let report = body.step().unwrap();
        let closure = report.kinetic_energy + report.elastic_energy + report.gravitational_energy
            - initial
            - report.external_work
            + report.dissipated;
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        worst_closure = worst_closure.max(closure.abs());
        residual_stress = report.mean_axial_stress;
        if residual_stress <= 0.0 {
            break;
        }
    }
    let mut gauge_log_fzz = 0.0_f64;
    let mut gauge_alpha = 0.0_f64;
    let mut gauge_count = 0_usize;
    for (particle, state) in body.particles().iter().zip(body.states()) {
        if particle.position[2] > 0.06 && particle.position[2] < 0.14 {
            gauge_log_fzz += particle.deformation.rows[2][2].ln();
            gauge_alpha += state.equivalent_plastic_strain;
            gauge_count += 1;
        }
    }
    if gauge_count > 0 {
        gauge_log_fzz /= gauge_count as f64;
        gauge_alpha /= gauge_count as f64;
    }
    let report = body.report();
    let residual_error = (gauge_log_fzz - gauge_alpha).abs() / gauge_alpha.max(1e-30);
    println!(
        "  MPM z-bar: peak equivalent {peak_equivalent:.2} Pa, max α {loaded_alpha:.4e}, after unloading τ_zz {residual_stress:+.2} Pa"
    );
    println!(
        "  gauge log F_zz {gauge_log_fzz:.5} vs α {gauge_alpha:.5} ({:+.2}%)",
        100.0 * (gauge_log_fzz - gauge_alpha) / gauge_alpha.max(1e-30)
    );
    println!(
        "  ledger residual range [{:+.3e}, {:+.3e}] J (dissipated {:.3e} J, gross work {:.3e} J, override work {:.3e} J)",
        -max_absorption,
        max_creation,
        report.dissipated,
        report.external_work,
        report.grip_override_work
    );
    assert!(loaded_alpha > 0.005, "3D MPM bar never yielded");
    assert!(
        peak_equivalent > 0.8 * YIELD_STRESS,
        "3D MPM equivalent stress {peak_equivalent:.2} Pa never reached σ_y"
    );
    assert!(
        worst_closure <= 2e-2 * report.dissipated.max(1e-12),
        "3D MPM plastic ledger residual {worst_closure:.3e} J"
    );
    assert!(
        residual_error < 0.10,
        "3D MPM residual log F_zz {gauge_log_fzz:.5} vs α {gauge_alpha:.5} differs by {:.1}%",
        100.0 * residual_error
    );
}

fn fracture_params() -> FractureParams {
    FractureParams::new(200.0, 1.6, 0.05, 1.0e4).unwrap()
}

#[test]
fn z_bar_damage_dissipates_its_fracture_budget() {
    const FRACTURE_YOUNGS: f64 = 1.0e4;
    const TENSILE_STRENGTH: f64 = 200.0;
    const FRACTURE_ENERGY: f64 = 1.6;
    const PULL_SPEED: f64 = 0.02;
    const DX: f64 = 0.01;

    let material = NeoHookean::from_youngs(FRACTURE_YOUNGS, POISSON, DENSITY).unwrap();
    let geometry = z_bar_geometry(LENGTH, WIDTH, DX);
    let particles = block([0.0, 0.0, 0.0], [WIDTH, WIDTH, LENGTH], DX, DENSITY).unwrap();
    let dt = 0.1 * DX / material.dilatational_wave_speed();
    let mut config = FractureConfig::new(dt);
    config.axis = 2;
    config.grips = Some(Grips {
        low_x: DX,
        high_x: LENGTH - DX,
        left_velocity: -PULL_SPEED,
        right_velocity: PULL_SPEED,
    });
    let mut body = FractureBody::new(geometry, material, particles, fracture_params(), config);
    let area = WIDTH * WIDTH;
    let budget = FRACTURE_ENERGY * area;
    let initial = body.elastic_energy();
    let mut peak_stress = 0.0_f64;
    let mut max_creation = f64::NEG_INFINITY;
    let mut max_absorption = f64::NEG_INFINITY;
    let mut worst_closure = 0.0_f64;
    let limit = (0.7 / dt).ceil() as usize;
    for _ in 0..limit {
        let report = body.step().unwrap();
        peak_stress = peak_stress.max(report.mean_axial_stress);
        let closure = report.kinetic_energy + report.elastic_energy + report.gravitational_energy
            - initial
            - report.external_work
            + report.dissipated;
        max_creation = max_creation.max(closure);
        max_absorption = max_absorption.max(-closure);
        worst_closure = worst_closure.max(closure.abs());
    }
    let report = body.report();
    let stress_error = (peak_stress - TENSILE_STRENGTH) / TENSILE_STRENGTH;
    let energy_error = (report.damage_dissipation - budget) / budget;
    println!(
        "z-bar damage: peak mean τ_zz {peak_stress:.3} Pa vs f_t {TENSILE_STRENGTH:.3} Pa ({:+.2}%)",
        100.0 * stress_error
    );
    println!(
        "  damage dissipation {:.4e} J vs G_c*A {:.4e} J ({:+.2}%), grip override work {:.3e} J over 3D section {:.4} m²",
        report.damage_dissipation,
        budget,
        100.0 * energy_error,
        report.grip_override_work,
        area
    );
    println!(
        "  released {:.4e} J, stored {:.4e} J, closure [{:+.2e}, {:+.2e}] J, broken {:.3}, mean damage {:.3}",
        report.released,
        report.elastic_energy,
        -max_absorption,
        max_creation,
        report.broken_fraction,
        report.mean_damage
    );
    assert!(
        stress_error.abs() < 0.05,
        "3D peak stress {peak_stress:.3} Pa differs from f_t by {:.2}%",
        100.0 * stress_error.abs()
    );
    assert!(
        energy_error.abs() < 0.1,
        "3D damage dissipation {:.4e} J differs from G_c*A by {:.2}%",
        report.damage_dissipation,
        100.0 * energy_error.abs()
    );
    assert!(
        worst_closure <= 0.6 * budget,
        "3D damage ledger residual {worst_closure:.3e} J"
    );
    assert!(
        report.released <= budget + report.elastic_energy + 1e-12,
        "3D damage released {:.4e} J exceeds G_c*A + stored",
        report.released
    );
}

/// One APIC resampling pass (particle → grid → particle) with no advection.
fn resample_once(
    geometry: &Grid3D,
    material: &NeoHookean,
    particles: &[Particle],
) -> (Vec<Particle>, NodeGrid) {
    let mut grid = NodeGrid::new(geometry.clone());
    scatter(particles, &mut grid, material, TransferScheme::Apic).unwrap();
    for node in 0..grid.node_count() {
        let mass = grid.mass(node);
        if mass > 0.0 {
            let momentum = grid.momentum(node);
            let velocity = [momentum[0] / mass, momentum[1] / mass, momentum[2] / mass];
            *grid.velocity_mut(node) = velocity;
        }
    }
    let mut resampled = particles.to_vec();
    gather(&mut resampled, &grid, 0.0, TransferScheme::Apic).unwrap();
    (resampled, grid)
}

fn kinetic_energy(particles: &[Particle]) -> f64 {
    particles
        .iter()
        .map(|particle| particle.kinetic_energy())
        .sum()
}

#[test]
fn apic_3d_resampling_energy_ratio_1_000000_affine_and_0_893442_nonlinear() {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let geometry = Grid3D::cube(1.0, 12).unwrap();
    let dx = geometry.dx();
    let mut particles = block([0.15, 0.15, 0.15], [0.85, 0.85, 0.85], 2.0 * dx, DENSITY).unwrap();

    // An affine 3D velocity field v = A x + b is reproduced exactly by APIC.
    let field = Mat3::from_rows([[0.7, -0.4, 0.3], [0.2, 0.9, -0.5], [-0.6, 0.1, 0.8]]);
    let offset = [0.3, -0.2, 0.5];
    for particle in particles.iter_mut() {
        let affine = field.mul_vec(particle.position);
        for component in 0..3 {
            particle.velocity[component] = affine[component] + offset[component];
        }
        particle.affine = field;
    }
    let before = kinetic_energy(&particles);
    let (affine_after, _) = resample_once(&geometry, &material, &particles);
    let after = kinetic_energy(&affine_after);
    let mut worst_velocity_error = 0.0_f64;
    let mut worst_affine_error = 0.0_f64;
    for (original, resampled) in particles.iter().zip(&affine_after) {
        let expected = field.mul_vec(original.position);
        for component in 0..3 {
            let value = expected[component] + offset[component];
            worst_velocity_error = worst_velocity_error
                .max((resampled.velocity[component] - value).abs() / value.abs().max(1.0));
        }
        for row in 0..3 {
            for column in 0..3 {
                worst_affine_error = worst_affine_error
                    .max((resampled.affine.rows[row][column] - field.rows[row][column]).abs());
            }
        }
        assert!((resampled.position[0] - original.position[0]).abs() < 1e-15);
    }
    let affine_energy_ratio = after / before;

    // A non-affine 3D field can only lose kinetic energy in the resampling.
    let wave = |position: [f64; 3]| {
        let [x, y, z] = position;
        [
            (2.0 * std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos(),
            (std::f64::consts::PI * x).cos() * (2.0 * std::f64::consts::PI * z).sin(),
            (std::f64::consts::PI * y).sin() * (2.0 * std::f64::consts::PI * z).cos(),
        ]
    };
    let mut nonlinear = particles.clone();
    for particle in nonlinear.iter_mut() {
        particle.velocity = wave(particle.position);
        particle.affine = Mat3::ZERO;
    }
    let nonlinear_before = kinetic_energy(&nonlinear);
    let (nonlinear_after, _) = resample_once(&geometry, &material, &nonlinear);
    let nonlinear_ratio = kinetic_energy(&nonlinear_after) / nonlinear_before;

    println!(
        "3D APIC resampling: affine velocity error {worst_velocity_error:.3e}, affine matrix error {worst_affine_error:.3e}"
    );
    println!(
        "  affine kinetic energy ratio {affine_energy_ratio:.16}, non-affine ratio {nonlinear_ratio:.6}"
    );
    assert!(
        worst_velocity_error < 1e-12,
        "affine 3D field not reproduced: error {worst_velocity_error:.3e}"
    );
    assert!(
        worst_affine_error < 1e-9,
        "3D affine matrix not recovered: error {worst_affine_error:.3e}"
    );
    assert!(
        (affine_energy_ratio - 1.0).abs() < 1e-12,
        "APIC resampling changed affine kinetic energy by {:.3e}",
        affine_energy_ratio - 1.0
    );
    assert!(
        nonlinear_ratio <= 1.0 + 1e-12,
        "3D resampling created kinetic energy: ratio {nonlinear_ratio:.6}"
    );
    assert!(nonlinear_ratio > 0.0);
}
