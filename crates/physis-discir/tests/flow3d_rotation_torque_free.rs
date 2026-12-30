//! A torque-free 3D sphere must stay non-rotating, and the sphere's rotational
//! inertia and the rigid-body velocity field must match their closed forms.

use physis_discir::flow3d::{
    Brinkman3D, Flow3DBody, FlowBounds3D, FlowConfig3D, IncompressibleFlow3D, RigidBody3D,
};
use physis_discir::{CflControl3D, Grid3D};

const FLUID_DENSITY: f64 = 998.0;
const RADIUS: f64 = 0.02;
const EXTENT: f64 = 0.1;
const VISCOSITY: f64 = 0.5;

#[test]
fn torque_free_sphere_does_not_spin_up() {
    let grid = Grid3D::cube(EXTENT, 12).unwrap();
    let config = FlowConfig3D::new(VISCOSITY / FLUID_DENSITY)
        .with_density(FLUID_DENSITY)
        .with_brinkman(Brinkman3D::new(1.0e-4))
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(1.0e-8);
    let body = RigidBody3D::new(
        [0.5 * EXTENT; 3],
        [0.0; 3],
        RADIUS,
        1003000.0,
        FLUID_DENSITY,
        [0.0; 3],
    )
    .unwrap();
    let mut coupled = Flow3DBody::new(grid, config, body).unwrap();
    let cfl = CflControl3D::new(1.0);
    let mut steps = 0usize;
    let mut worst_angular_residual: f64 = 0.0;
    while coupled.time() < 0.5 - 1e-12 {
        let step = coupled.step(&cfl, 1.0e9, None).unwrap();
        worst_angular_residual = worst_angular_residual.max(step.angular_residual_relative());
        steps += 1;
    }
    let omega = coupled.body().angular_velocity;
    let drift = omega[0].hypot(omega[1]).hypot(omega[2]);
    println!(
        "torque-free sphere: {steps} steps, angular velocity ({:.3e}, {:.3e}, {:.3e}) rad/s, \
         worst angular-momentum residual {:.2e}",
        omega[0], omega[1], omega[2], worst_angular_residual
    );
    assert!(
        drift < 1.0e-14,
        "a torque-free sphere spun up to {drift:e} rad/s"
    );
    assert!(
        worst_angular_residual < 1.0e-10
            || coupled
                .flow()
                .angular_momentum()
                .iter()
                .all(|l| l.abs() < 1.0e-12),
        "worst angular-momentum residual {:.3e} exceeds 1e-10",
        worst_angular_residual
    );
}

#[test]
fn sphere_inertia_and_rotation_field_match_the_formulae() {
    let body = RigidBody3D::new(
        [0.5 * EXTENT; 3],
        [0.0; 3],
        RADIUS,
        7850.0,
        FLUID_DENSITY,
        [0.0; 3],
    )
    .unwrap();
    let inertia = 0.4 * body.mass() * RADIUS * RADIUS;
    assert!((body.moment_of_inertia() - inertia).abs() < 1.0e-18);

    let grid = Grid3D::cube(EXTENT, 16).unwrap();
    let region = body.region(&grid);
    let added = body.rotational_added_inertia(FLUID_DENSITY, &region, &grid);
    assert!(
        added > 0.0,
        "the displaced fluid carries rotational inertia"
    );

    let brinkman = Brinkman3D {
        solid_velocity: [1.0, 2.0, 3.0],
        solid_angular_velocity: [0.0, 0.0, 2.0],
        solid_pivot: [0.5, 0.5, 0.5],
        ..Brinkman3D::new(1.0e-4)
    };
    // ω × r = (0, 0, 2) × (0.1, 0.2, 0) = (-0.4, 0.2, 0).
    let velocity = brinkman.solid_velocity_at([0.6, 0.7, 0.5]);
    assert!((velocity[0] - 0.6).abs() < 1.0e-15, "{velocity:?}");
    assert!((velocity[1] - 2.2).abs() < 1.0e-15, "{velocity:?}");
    assert!((velocity[2] - 3.0).abs() < 1.0e-15, "{velocity:?}");
}

#[test]
fn the_angular_update_uses_the_fluid_torque_and_added_inertia() {
    let mut body =
        RigidBody3D::new([0.5 * EXTENT; 3], [0.0; 3], RADIUS, 7850.0, 998.0, [0.0; 3]).unwrap();
    let inertia = body.moment_of_inertia();
    let added = 0.5 * inertia;
    let dt = 1.0e-4;
    let fluid_torque = [0.0, 0.0, 1.0e-6];
    let step = body
        .advance(dt, [0.0; 3], fluid_torque, 0.0, added, None)
        .unwrap();
    let expected_torque = -fluid_torque[2] / dt;
    // The fluid cells inside the sphere come off its own inertia.
    let carried = inertia * (1.0 - 998.0 / 7850.0) + added;
    let expected_omega = expected_torque * dt / carried;
    assert!((step.torque[2] - expected_torque).abs() < 1.0e-12);
    assert!(
        (step.angular_velocity[2] - expected_omega).abs() < 1.0e-12 * expected_omega.abs(),
        "omega {:e} vs {:e}",
        step.angular_velocity[2],
        expected_omega
    );
    assert!(step.angular_velocity[2] < 0.0);
}

#[test]
fn angular_impulse_budget_matches_the_fluid_change() {
    let grid = Grid3D::cube(1.0, 8).unwrap();
    let config = FlowConfig3D::new(0.01)
        .with_density(1.2)
        .with_bounds(FlowBounds3D::periodic());
    let mut flow = IncompressibleFlow3D::new(grid, config).unwrap();
    flow.set_velocity_fn(|_, y, _| [y - 0.5, 0.0, 0.0]);
    flow.set_body_pivot([0.5, 0.5, 0.5]);
    let before = flow.angular_momentum();
    let step = flow
        .step(&CflControl3D::default(), 1.0, None, None)
        .unwrap();
    let after = flow.angular_momentum();
    let a = step.angular_impulse;
    let mut expected = [0.0; 3];
    for term in [
        a.advective,
        a.viscous,
        a.pressure,
        a.body,
        a.buoyancy,
        a.inflow,
    ] {
        for k in 0..3 {
            expected[k] += term[k];
        }
    }
    for (k, slot) in expected.iter_mut().enumerate() {
        *slot += a.enforcement[k] - a.outflow[k];
    }
    let scale = before[2]
        .abs()
        .max(after[2].abs())
        .max(expected[2].abs())
        .max(1.0e-12);
    let residual = (after[2] - before[2] - expected[2]).abs() / scale;
    println!(
        "sheared periodic angular ledger: before {:.6e}, after {:.6e}, expected {:.6e}, residual {:.3e}",
        before[2], after[2], expected[2], residual
    );
    assert!(
        before[2].abs() > 1.0e-2,
        "the shear must carry angular momentum"
    );
    assert!(
        residual < 1.0e-10,
        "angular impulse residual {:.3e} exceeds 1e-10",
        residual
    );
}
