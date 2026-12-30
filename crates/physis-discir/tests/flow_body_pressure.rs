//! 2D immersed-body pressure force: the projection delivers both a pressure
//! impulse and moment to the body, and the body dynamics must include them.

use physis_discir::flow::{Brinkman, FlowBounds, FlowConfig, IncompressibleFlow, RigidBody2D};
use physis_discir::{CflControl, Grid2D};

fn step_body(
    flow: &mut IncompressibleFlow,
    body: &mut RigidBody2D,
    region: &mut physis_discir::Region,
    grid: &Grid2D,
    cfl: &CflControl,
    with_pressure: bool,
) -> (
    physis_discir::flow::FlowStep,
    physis_discir::flow::BodyStep,
    RigidBody2D,
) {
    let rho = flow.config().density;
    let body_before = *body;
    let dt = flow.clamp_dt(cfl, 0.002).unwrap();
    flow.set_body_velocity(body.velocity);
    flow.set_body_angular_velocity(body.angular_velocity);
    flow.set_body_pivot(body.centre);
    let flow_step = flow.step(cfl, dt, None, Some(region)).unwrap();
    let pressure_impulse = if with_pressure {
        [
            -flow_step.body_pressure_impulse[0],
            -flow_step.body_pressure_impulse[1],
        ]
    } else {
        [0.0, 0.0]
    };
    let pressure_moment = if with_pressure {
        -flow.body_pressure_moment()
    } else {
        0.0
    };
    let added_mass = 4.0 * rho * region.count() as f64 * grid.volume();
    let added_inertia = body.rotational_added_inertia(rho, region, grid);
    let body_step = if with_pressure {
        body.advance_with_pressure(
            flow_step.dt,
            flow_step.impulse.drag,
            pressure_impulse,
            flow_step.penalty_torque,
            pressure_moment,
            added_mass,
            added_inertia,
            Some(grid),
        )
    } else {
        body.advance(
            flow_step.dt,
            flow_step.impulse.drag,
            flow_step.penalty_torque,
            added_mass,
            added_inertia,
            Some(grid),
        )
    }
    .unwrap();
    *region = body.region(grid);
    (flow_step, body_step, body_before)
}

#[test]
fn falling_disk_receives_the_pressure_impulse_and_falls_slower_than_drag_only() {
    let grid = Grid2D::square(1.0, 32).unwrap();
    let rho = 1.0;
    let config = FlowConfig::new(0.02)
        .with_density(rho)
        .with_brinkman(Brinkman::new(1.0e-3))
        .with_bounds(FlowBounds::no_slip())
        .with_pressure_tolerance(1.0e-10);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let mut body =
        RigidBody2D::new([0.5, 0.6], [0.0, 0.0], 0.0, 0.08, 2.0, rho, [0.0, -9.81]).unwrap();
    let mut region = body.region(&grid);
    let cfl = CflControl::new(0.5);
    let mut worst_pressure = 0.0_f64;
    let mut compared = false;
    for _ in 0..5 {
        let (flow_step, body_step, mut body_before) =
            step_body(&mut flow, &mut body, &mut region, &grid, &cfl, true);
        let pressure_on_body = [
            -flow_step.body_pressure_impulse[0],
            -flow_step.body_pressure_impulse[1],
        ];
        worst_pressure = worst_pressure
            .max(pressure_on_body[0].abs())
            .max(pressure_on_body[1].abs());
        let net_weight = (2.0 - rho) * body.area();
        let expected_force = [
            (-flow_step.impulse.drag[0] + pressure_on_body[0]) / flow_step.dt
                + net_weight * body.gravity[0],
            (-flow_step.impulse.drag[1] + pressure_on_body[1]) / flow_step.dt
                + net_weight * body.gravity[1],
        ];
        assert!(
            (body_step.force[0] - expected_force[0]).abs() < 1e-9,
            "force x {:?} vs {:?}",
            body_step.force,
            expected_force
        );
        assert!(
            (body_step.force[1] - expected_force[1]).abs() < 1e-9,
            "force y {:?} vs {:?}",
            body_step.force,
            expected_force
        );
        if !compared && worst_pressure > 1e-6 {
            // The same flow step and the same pre-step body with the pressure
            // term dropped: the pressure force must reduce the fall.
            let added_mass = 4.0 * rho * region.count() as f64 * grid.volume();
            let added_inertia = body_before.rotational_added_inertia(rho, &region, &grid);
            let drag_only = body_before
                .advance(
                    flow_step.dt,
                    flow_step.impulse.drag,
                    flow_step.penalty_torque,
                    added_mass,
                    added_inertia,
                    Some(&grid),
                )
                .unwrap();
            assert!(
                body.velocity[1] > drag_only.velocity[1],
                "pressure-aware velocity {:e} must be less negative than drag-only {:e}",
                body.velocity[1],
                drag_only.velocity[1]
            );
            compared = true;
        }
    }
    assert!(
        worst_pressure > 1e-5,
        "the falling disk must receive a measurable pressure impulse, got {worst_pressure:e}"
    );
    assert!(compared, "a pressure-coupled step must have been compared");
    assert!(body.velocity[1] < 0.0, "the dense disk must still fall");
}

#[test]
fn falling_ellipse_receives_a_pressure_moment_and_spins() {
    let grid = Grid2D::square(1.0, 48).unwrap();
    let rho = 1.0;
    let config = FlowConfig::new(0.02)
        .with_density(rho)
        .with_brinkman(Brinkman::new(1.0e-3))
        .with_bounds(FlowBounds::no_slip())
        .with_pressure_tolerance(1.0e-10);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let mut body = RigidBody2D::new_ellipse(
        [0.5, 0.6],
        [0.0, 0.0],
        0.0,
        0.4,
        [0.1, 0.05],
        2.0,
        rho,
        [0.0, -9.81],
    )
    .unwrap();
    let mut region = body.region(&grid);
    let cfl = CflControl::new(0.5);
    let mut worst_moment = 0.0_f64;
    for _ in 0..8 {
        let before = body;
        let (flow_step, body_step, _) =
            step_body(&mut flow, &mut body, &mut region, &grid, &cfl, true);
        let pressure_moment = -flow.body_pressure_moment();
        let expected_torque = (-flow_step.penalty_torque + pressure_moment) / flow_step.dt;
        assert!(
            (body_step.torque - expected_torque).abs() < 1e-12,
            "torque {} vs expected {}",
            body_step.torque,
            expected_torque
        );
        assert!(
            (body.angular_velocity - before.angular_velocity).abs() > 0.0
                || pressure_moment.abs() < 1e-18,
            "a nonzero pressure moment must change the spin"
        );
        worst_moment = worst_moment.max(pressure_moment.abs());
    }
    assert!(
        worst_moment > 1e-8,
        "the tilted ellipse must receive a pressure moment, got {worst_moment:e}"
    );
    assert!(
        body.angular_velocity.abs() > 1e-4,
        "{:e}",
        body.angular_velocity
    );
    assert!((body.angle - 0.4).abs() > 1e-5, "{:e}", body.angle);
}

/// Couples a released disk to still fluid for `steps` steps of 2 ms, returning
/// the vertical velocity after each.
fn release(rho_s: f64, centre_y: f64, steps: usize) -> Vec<f64> {
    let grid = Grid2D::square(1.0, 64).unwrap();
    let rho = 1000.0;
    let config = FlowConfig::new(1.0e-6)
        .with_density(rho)
        .with_brinkman(Brinkman::new(1.0e-6))
        .with_bounds(FlowBounds::no_slip())
        .with_pressure_tolerance(1.0e-12);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    let mut body = RigidBody2D::new(
        [0.5, centre_y],
        [0.0; 2],
        0.0,
        0.1,
        rho_s,
        rho,
        [0.0, -9.81],
    )
    .unwrap();
    let mut region = body.region(&grid);
    let cfl = CflControl::default();
    (0..steps)
        .map(|_| {
            step_body(&mut flow, &mut body, &mut region, &grid, &cfl, true);
            body.velocity[1]
        })
        .collect()
}

/// Inviscid theory for a disk starting from rest: the added mass equals the
/// displaced mass, so `a = (rho_s - rho_f) / (rho_s + rho_f) g`.
#[test]
fn a_released_disk_accelerates_at_the_added_mass_rate() {
    for rho_s in [2000.0, 500.0] {
        let velocity = release(rho_s, 0.5, 25);
        let acceleration = (velocity[24] - velocity[9]) / (15.0 * 0.002);
        let theory = (rho_s - 1000.0) / (rho_s + 1000.0) * -9.81;
        let ratio = acceleration / theory;
        assert!((0.85..1.1).contains(&ratio), "rho_s {rho_s}: {ratio}");
    }
}

/// The added-mass term carries the last velocity change forward. A wall stops
/// that change too, or the body would rebound from an inelastic contact.
#[test]
fn a_disk_dropped_onto_the_floor_does_not_bounce() {
    let velocity = release(3000.0, 0.115, 80);
    let contact = velocity
        .windows(2)
        .position(|pair| pair[0] < 0.0 && pair[1] >= 0.0)
        .expect("the disk reaches the floor");
    let rebound = velocity[contact..].iter().copied().fold(0.0, f64::max);
    let impact = velocity[contact].abs();
    assert!(rebound < 0.05 * impact, "rebound {rebound} after {impact}");
}
