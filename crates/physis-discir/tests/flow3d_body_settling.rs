//! A sphere translates through a viscous 3D box under gravity.
//!
//! The Brinkman penalty transfers the fluid force to the rigid sphere, whose
//! weight is `(ρ_s − ρ_f) V g`. At steady state the measured downward speed is
//! compared with the Stokes terminal velocity `2 Δρ g a²/(9 μ)`; the Reynolds
//! number and the Schiller–Naumann correction are reported. A second test
//! audits the body + fluid momentum ledger on every step.

use physis_discir::flow3d::{
    Brinkman3D, Flow3DBody, Flow3DBodyRun, FlowBounds3D, FlowConfig3D, RigidBody3D,
};
use physis_discir::{CflControl3D, Grid3D};

const FLUID_DENSITY: f64 = 998.0;
const SOLID_DENSITY: f64 = 1003.0;
const RADIUS: f64 = 0.01;
const EXTENT: f64 = 0.1;
const GRAVITY: f64 = 9.81;
const VISCOSITY: f64 = 0.5;

fn body() -> RigidBody3D {
    RigidBody3D::new(
        [0.5 * EXTENT, 0.5 * EXTENT, 0.5 * EXTENT],
        [0.0; 3],
        RADIUS,
        SOLID_DENSITY,
        FLUID_DENSITY,
        [0.0, -GRAVITY, 0.0],
    )
    .unwrap()
}

fn settling_run(n: usize, duration: f64) -> (Flow3DBodyRun, usize) {
    let grid = Grid3D::cube(EXTENT, n).unwrap();
    let config = FlowConfig3D::new(VISCOSITY / FLUID_DENSITY)
        .with_density(FLUID_DENSITY)
        .with_brinkman(Brinkman3D::new(1.0e-4))
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(1.0e-8);
    let mut coupled = Flow3DBody::new(grid, config, body()).unwrap();
    let cfl = CflControl3D::new(1.0);
    let tolerance = 1e-12 * duration.max(1.0);
    let mut steps = 0usize;
    let mut worst_residual: f64 = 0.0;
    let mut worst_torque: f64 = 0.0;
    let mut region_changes = 0usize;
    while coupled.time() < duration - tolerance {
        let remaining = duration - coupled.time();
        let step = coupled.step(&cfl, remaining, None).unwrap();
        worst_residual = worst_residual.max(step.momentum_residual_relative());
        worst_torque = worst_torque.max(
            step.body.torque[0]
                .hypot(step.body.torque[1])
                .hypot(step.body.torque[2]),
        );
        region_changes += usize::from(step.region_changed);
        steps += 1;
    }
    let run = Flow3DBodyRun {
        steps,
        time: coupled.time(),
        body: *coupled.body(),
        worst_momentum_residual: worst_residual,
        worst_torque,
    };
    (run, region_changes)
}

#[test]
fn dense_sphere_settles_near_stokes() {
    let (run, region_changes) = settling_run(20, 0.8);
    println!("{run}");
    println!(
        "region re-rasterisation changed the mask on {region_changes} of {} steps",
        run.steps
    );
    let measured = run.body.velocity[1];
    let stokes =
        2.0 * (SOLID_DENSITY - FLUID_DENSITY) * GRAVITY * RADIUS * RADIUS / (9.0 * VISCOSITY);
    let reynolds = FLUID_DENSITY * measured.abs() * 2.0 * RADIUS / VISCOSITY;
    let schiller = 1.0 + 0.15 * reynolds.powf(0.687);
    let corrected = if reynolds > 0.1 {
        stokes / schiller
    } else {
        stokes
    };
    let error = (measured.abs() - corrected).abs() / corrected;
    println!(
        "measured settling speed {:.6e} m/s, Stokes {:.6e} m/s, Re {:.3e} \
         (Schiller-Naumann factor {:.4}), reference {:.6e} m/s, error {:.2}%",
        measured.abs(),
        stokes,
        reynolds,
        schiller,
        corrected,
        100.0 * error
    );
    println!(
        "net force ({:.6e}, {:.6e}, {:.6e}) N, distance travelled {:.6e} m, \
         worst torque {:.3e} N·m (rotation not integrated)",
        run.body.force[0],
        run.body.force[1],
        run.body.force[2],
        run.body.travelled,
        run.worst_torque
    );
    assert!(measured < 0.0, "the denser sphere must settle downward");
    assert!(
        run.body.travelled > 0.0,
        "the sphere must translate through the grid"
    );
    assert!(
        reynolds < 0.1,
        "Re = {reynolds:e} must stay in the Stokes regime"
    );
    assert!(
        error < 0.10,
        "settling speed {measured:e} differs from {corrected:e} by {:.2}%",
        100.0 * error
    );
    assert!(
        run.worst_momentum_residual < 1.0e-10,
        "worst body + fluid momentum residual {:.3e} exceeds 1e-10",
        run.worst_momentum_residual
    );
    assert!(
        run.worst_torque < 1.0e-12,
        "a centred sphere should not feel a torque, saw {:.3e} N·m",
        run.worst_torque
    );
}

#[test]
fn momentum_ledger_closes_every_step() {
    let grid = Grid3D::cube(EXTENT, 16).unwrap();
    let config = FlowConfig3D::new(VISCOSITY / FLUID_DENSITY)
        .with_density(FLUID_DENSITY)
        .with_brinkman(Brinkman3D::new(1.0e-4))
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(1.0e-8);
    let mut coupled = Flow3DBody::new(grid, config, body()).unwrap();
    let cfl = CflControl3D::new(1.0);
    let mut worst: f64 = 0.0;
    let mut steps = 0usize;
    let mut region_changes = 0usize;
    while coupled.time() < 0.5 - 1e-12 {
        let step = coupled.step(&cfl, 1.0e9, None).unwrap();
        worst = worst.max(step.momentum_residual_relative());
        region_changes += usize::from(step.region_changed);
        steps += 1;
    }
    println!(
        "momentum ledger: {steps} steps, worst body + fluid relative residual {worst:.3e}, \
         mask changed on {region_changes} steps"
    );
    assert!(
        worst < 1.0e-10,
        "worst body + fluid momentum residual {worst:.3e} exceeds 1e-10"
    );
    assert!(
        coupled.body().velocity[1] < 0.0,
        "the sphere must be moving for the ledger to balance real impulses"
    );
}

#[test]
fn momentum_ledger_closes_with_a_declared_external_force() {
    let grid = Grid3D::cube(EXTENT, 16).unwrap();
    let config = FlowConfig3D::new(VISCOSITY / FLUID_DENSITY)
        .with_density(FLUID_DENSITY)
        .with_brinkman(Brinkman3D::new(1.0e-4))
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(1.0e-8);
    let mut gravity_free = body();
    gravity_free.gravity = [0.0; 3];
    gravity_free.external_force = [0.3, 0.0, 0.0];
    assert!(gravity_free.released());
    let mut coupled = Flow3DBody::new(grid, config, gravity_free).unwrap();
    let cfl = CflControl3D::new(1.0);
    let mut worst: f64 = 0.0;
    for _ in 0..5 {
        let step = coupled.step(&cfl, 1.0e-4, None).unwrap();
        worst = worst.max(step.momentum_residual_relative());
    }
    assert!(
        coupled.body().velocity[0] > 0.0,
        "the declared external force must accelerate the sphere, got {:?}",
        coupled.body().velocity
    );
    assert!(
        worst < 1.0e-10,
        "worst body + fluid momentum residual {worst:.3e} exceeds 1e-10"
    );
}
