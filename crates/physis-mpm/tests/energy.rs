//! Undamped free vibration: how much energy does MPM move on its own?
//!
//! The body is the first axial mode of the slender bar from `wave_speed.rs`,
//! with gravity off and open walls, so nothing physical can change the total
//! energy `E = K + W`. Two schemes are run over the same 200 steps:
//!
//! - **APIC** carries the affine velocity gradient, so only the genuinely
//!   non-affine part of the field is smoothed away.
//! - **PIC** averages every particle velocity onto the grid and back, which is
//!   the textbook transfer-damping mechanism.
//!
//! Running APIC at half the step separates the two error sources: the part
//! that shrinks with `dt` is the leapfrog energy wobble (time integration), the
//! part that survives is the transfer's own damping (grid resolution).

use physis_discir::Grid3D;
use physis_mpm::{Mat3, Mpm, MpmConfig, NeoHookean, TransferScheme, block};

const STEPS: usize = 200;
const LENGTH: f64 = 0.5;
const WIDTH: f64 = 0.04;
const CELLS: usize = 25;
const POISSON: f64 = 0.35;
const YOUNGS: f64 = 1.0e5;
const DENSITY: f64 = 1000.0;
const AMPLITUDE: f64 = 0.002;
const PADDING: usize = 3;

fn vibrating_bar(scheme: TransferScheme, step_scale: f64, cells: usize) -> Mpm {
    let material = NeoHookean::from_youngs(YOUNGS, POISSON, DENSITY).unwrap();
    let dx = LENGTH / cells as f64;
    let pad = PADDING as f64 * dx;
    let across = (WIDTH / dx).round() as usize;
    let geometry = Grid3D::new(
        -pad,
        -pad,
        -pad,
        LENGTH + pad,
        WIDTH + pad,
        WIDTH + pad,
        cells + 2 * PADDING,
        across + 2 * PADDING,
        across + 2 * PADDING,
    )
    .unwrap();
    let mut particles = block([0.0, 0.0, 0.0], [LENGTH, WIDTH, WIDTH], dx, DENSITY).unwrap();
    for particle in particles.iter_mut() {
        let phase = std::f64::consts::PI * particle.position[0] / LENGTH;
        let strain = -AMPLITUDE * std::f64::consts::PI / LENGTH * phase.sin();
        particle.position[0] += AMPLITUDE * phase.cos();
        particle.deformation =
            Mat3::diag([1.0 + strain, 1.0 - POISSON * strain, 1.0 - POISSON * strain]);
    }
    let dt = step_scale * 0.1 * dx / material.dilatational_wave_speed();
    let mut config = MpmConfig::new(dt);
    config.scheme = scheme;
    Mpm::new(geometry, material, particles, config)
}

/// Largest relative energy excursion over `steps`, plus the per-step series.
fn drift(mut mpm: Mpm, steps: usize) -> (f64, Vec<f64>) {
    let initial = mpm.energies()[3];
    let mut worst = 0.0_f64;
    let mut series = Vec::with_capacity(steps / 20 + 1);
    for step in 0..steps {
        mpm.step().unwrap();
        let relative = (mpm.energies()[3] - initial) / initial;
        worst = worst.max(relative.abs());
        if step % 20 == 19 {
            series.push(relative);
        }
    }
    (worst, series)
}

#[test]
fn undamped_vibration_drift_is_under_two_percent() {
    let (apic, series) = drift(vibrating_bar(TransferScheme::Apic, 1.0, CELLS), STEPS);
    let (apic_fine, _) = drift(vibrating_bar(TransferScheme::Apic, 0.5, CELLS), STEPS);
    let (apic_finer, _) = drift(vibrating_bar(TransferScheme::Apic, 1.0, 2 * CELLS), STEPS);
    let (pic, _) = drift(vibrating_bar(TransferScheme::Pic, 1.0, CELLS), STEPS);

    println!("undamped free vibration of the 25-cell bar, {STEPS} steps");
    println!(
        "  APIC               drift {:.3}%  (half dt: {:.3}%, double cells: {:.3}%)",
        100.0 * apic,
        100.0 * apic_fine,
        100.0 * apic_finer
    );
    println!("  PIC                drift {:.3}%", 100.0 * pic);
    println!(
        "  APIC series every 20 steps: [{}]",
        series
            .iter()
            .map(|value| format!("{:+.2}%", 100.0 * value))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!(
        "  dt-dependent share of the APIC band: {:.3}%, resolution share: {:.3}%",
        100.0 * (apic - apic_fine),
        100.0 * apic_fine
    );

    assert!(
        apic < 0.02,
        "APIC energy drift {:.3}% exceeds 2%",
        100.0 * apic
    );
    // Transfer damping is what PIC adds: it must be the dominant term.
    assert!(
        pic > 10.0 * apic,
        "PIC drift {:.1}% is not clearly worse than APIC {:.3}%, so the reported band is not transfer-dominated",
        100.0 * pic,
        100.0 * apic
    );
}
