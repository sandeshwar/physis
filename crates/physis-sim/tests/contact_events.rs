//! Surface values chosen per contact, and the report of what contacts did.

use physis_sim::contact::{Body, ContactEvent, InertiaTensor, PairMaterial, Step, World};
use physis_sim::geometry::Mesh;

type V = [f64; 3];

fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}

/// A box that can turn, with edges `2 h`.
fn block(h: V, mass: f64) -> Body {
    let vertices = (0..8)
        .map(|k| std::array::from_fn(|i| if k & (1 << i) == 0 { -h[i] } else { h[i] }))
        .collect();
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let triangles = faces
        .into_iter()
        .flat_map(|[a, b, c, d]| [[a, b, c], [c, d, a]])
        .collect();
    let mut body = Body::moving_mesh(Mesh::new(vertices, triangles).unwrap(), mass);
    let [x, y, z] = h.map(|edge| mass * edge * edge / 3.0);
    body.mesh_inertia_tensor =
        Some(InertiaTensor::new([y + z, x + z, x + y, 0.0, 0.0, 0.0]).unwrap());
    body
}

fn kinetic(world: &World) -> f64 {
    let turn = |q: [f64; 4], v: V| {
        // Inverse rotation by a unit quaternion.
        let u = [-q[1], -q[2], -q[3]];
        let cross = |a: V, b: V| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let t = cross(u, v);
        let second = cross(u, t);
        std::array::from_fn(|i| v[i] + 2.0 * (q[0] * t[i] + second[i]))
    };
    world
        .bodies()
        .iter()
        .filter(|b| b.mass > 0.0)
        .map(|b| {
            let spin = match &b.mesh_inertia_tensor {
                Some(tensor) => {
                    let spin = turn(b.orientation, b.angular_velocity);
                    dot(spin, tensor.momentum(spin))
                }
                None => 0.4 * b.mass * 0.01 * dot(b.angular_velocity, b.angular_velocity),
            };
            0.5 * (b.mass * dot(b.velocity, b.velocity) + spin)
        })
        .sum()
}

/// Two blocks and a ball of radius 0.1 about to meet on a floor.
fn crowd(gravity: f64) -> World {
    let mut world = World::new([0.0, 0.0, -gravity]);
    world.add(Body::plane([0.0, 0.0, 1.0], 0.0));
    let mut lower = block([0.2, 0.15, 0.1], 3.0);
    lower.position = [0.0, 0.0, 0.3];
    lower.velocity = [0.5, 0.2, -2.0];
    lower.angular_velocity = [1.0, 2.0, -1.0];
    world.add(lower);
    let mut upper = block([0.1, 0.1, 0.1], 1.0);
    upper.position = [0.05, 0.02, 0.8];
    upper.velocity = [0.0, 0.0, -4.0];
    upper.angular_velocity = [-3.0, 1.0, 0.5];
    world.add(upper);
    let mut ball = Body::sphere([-0.1, 0.0, 1.2], 0.1, 2.0);
    ball.velocity = [0.0, 0.0, -5.0];
    ball.angular_velocity = [0.0, 9.0, 4.0];
    ball.rolling_friction = 0.05;
    ball.torsional_friction = 0.05;
    world.add(ball);
    world
}

const SURFACE: PairMaterial = PairMaterial {
    friction: Some(0.3),
    restitution: Some(0.4),
    rolling_friction: None,
    torsional_friction: None,
};

/// The same values give the same motion, to the last bit, however they are set.
#[test]
fn choosing_values_per_contact_does_not_change_the_solver() {
    let mut fixed = crowd(9.81);
    for (i, j) in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] {
        fixed.set_pair_material(i, j, SURFACE).unwrap();
    }
    let mut chosen = crowd(9.81);
    let mut touched = 0;
    for _ in 0..400 {
        let expected: Step = fixed.step(2e-3).unwrap();
        let (step, events) = chosen.step_with(2e-3, &|_| SURFACE).unwrap();
        assert_eq!(step, expected);
        touched += events.len();
        for (a, b) in fixed.bodies().iter().zip(chosen.bodies()) {
            assert_eq!(a.position, b.position);
            assert_eq!(a.velocity, b.velocity);
            assert_eq!(a.angular_velocity, b.angular_velocity);
            assert_eq!(a.orientation, b.orientation);
        }
    }
    assert!(touched > 100);
}

/// Without gravity only contacts change the kinetic energy and momentum.
#[test]
fn reported_losses_and_impulses_add_up() {
    let mut world = crowd(0.0);
    let start = kinetic(&world);
    let momentum = |world: &World| -> V {
        std::array::from_fn(|axis| {
            let moving = world.bodies().iter();
            moving.map(|b| b.mass * b.velocity[axis]).sum()
        })
    };
    let momentum_before = momentum(&world);
    let mut lost = 0.0;
    let mut from_floor = [0.0; 3];
    let mut pairs = std::collections::BTreeSet::new();
    let mut last = 0.0;
    for _ in 0..300 {
        let (_, events) = world.step_with(2e-3, &|_| SURFACE).unwrap();
        for event in &events {
            lost += event.energy_lost;
            pairs.insert(event.point.bodies);
            if event.point.bodies[0] == 0 {
                // The floor comes first, so the bodies get the opposite.
                from_floor = std::array::from_fn(|i| from_floor[i] - event.impulse[i]);
            }
            assert!(event.time >= last && event.time <= world.time() + 1e-12);
            assert!(event.normal_impulse() > 0.0);
            let friction = norm(event.friction_impulse());
            assert!(friction <= 0.3 * event.normal_impulse() * (1.0 + 1e-9));
            last = event.time;
        }
    }
    assert!(pairs.len() >= 3, "{pairs:?}");
    let end = kinetic(&world);
    assert!(start - end > 5.0);
    assert!(
        (start - end - lost).abs() < 1e-8 * start,
        "{start} {end} {lost}"
    );
    let momentum_after = momentum(&world);
    for axis in 0..3 {
        let change = momentum_after[axis] - momentum_before[axis];
        assert!((change - from_floor[axis]).abs() < 1e-9);
    }
}

#[test]
fn a_value_can_depend_on_the_place_and_speed() {
    // A long block falls flat on two bumps, one bouncy and one dead.
    let mut world = World::new([0.0; 3]);
    let mut bar = block([1.0, 0.1, 0.1], 1.0);
    bar.velocity = [0.0, 0.0, -2.0];
    world.add(bar);
    for x in [-0.9, 0.9] {
        world.add(Body::sphere([x, 0.0, -0.3], 0.1, 0.0));
    }
    let (_, events) = world
        .step_with(0.2, &|contact| PairMaterial {
            friction: Some(0.0),
            restitution: Some(if contact.position[0] > 0.0 { 1.0 } else { 0.0 }),
            ..PairMaterial::default()
        })
        .unwrap();
    let after = |side: f64| -> &ContactEvent {
        let mut on_side = events.iter().filter(|e| e.point.position[0] * side > 0.0);
        on_side.next().unwrap()
    };
    for side in [-1.0, 1.0] {
        let event = after(side);
        assert!((event.point.position[0] - 0.9 * side).abs() < 1e-9);
        assert!((event.point.position[2] + 0.2).abs() < 1e-9);
        assert!((event.point.closing_speed() - 2.0).abs() < 1e-12);
        let rebound = dot(event.velocity_after, event.point.normal);
        let expected = if side > 0.0 { 2.0 } else { 0.0 };
        assert!((rebound - expected).abs() < 1e-9, "{side} {rebound}");
    }
}

/// Gravity pulls at a gripping contact in every step, which is not sliding.
#[test]
fn a_gripping_contact_does_not_slide() {
    for (friction, grips) in [(0.8, true), (0.2, false)] {
        let (sin, cos) = 30.0_f64.to_radians().sin_cos();
        let mut world = World::new([9.81 * sin, 0.0, -9.81 * cos]);
        world.add(Body::plane([0.0, 0.0, 1.0], 0.0));
        world.add(Body::cuboid([0.0, 0.0, 0.1], [0.1; 3], 1.0));
        let law = |_: &_| PairMaterial {
            friction: Some(friction),
            ..PairMaterial::default()
        };
        world.step_with(0.01, &law).unwrap();
        let (_, events) = world.step_with(0.01, &law).unwrap();
        let event = events.last().unwrap();
        let speed = norm(event.point.sliding());
        if grips {
            assert!(speed < 1e-12, "{speed}");
            assert!(norm(event.sliding_after()) < 1e-12);
        } else {
            assert!(speed > 0.02, "{speed}");
        }
    }
}

#[test]
fn an_impossible_value_is_refused_and_changes_nothing() {
    let mut world = crowd(9.81);
    let result = world.step_with(1.0, &|_| PairMaterial {
        restitution: Some(1.5),
        ..PairMaterial::default()
    });
    assert!(result.unwrap_err().contains("restitution"));
    assert_eq!(world.time(), 0.0);
    assert_eq!(world.bodies()[1].position, [0.0, 0.0, 0.3]);
}

/// With several corners held, a box on the floor stays perfectly still, and one
/// that slides loses speed at the rate that friction sets.
#[test]
fn held_corners_support_a_box_without_rocking() {
    let mut world = World::new([0., 0., -9.81]);
    assert!(!world.mesh_plane_corners());
    world.set_mesh_plane_corners(true);
    assert!(world.mesh_plane_corners());
    world.add(Body::plane([0., 0., 1.], 0.));
    let h = [0.3, 0.05, 0.02];
    let mut body = block(h, 2.);
    body.position = [0., 0., h[2]];
    body.velocity = [1., 0., 0.];
    let i = world.add(body);
    let law = |_: &physis_sim::contact::ContactPoint| PairMaterial {
        friction: Some(0.4),
        restitution: Some(0.),
        ..PairMaterial::default()
    };
    let mut points = 0;
    for step in 1..=100 {
        let (_, events) = world.step_with(1e-3, &law).unwrap();
        points = points.max(events.len());
        let body = &world.bodies()[i];
        let expected = 1. - 0.4 * 9.81 * 1e-3 * f64::from(step);
        assert!((body.velocity[0] - expected).abs() < 1e-9);
        assert!(norm(body.angular_velocity) < 1e-9);
        assert!((body.position[2] - h[2]).abs() < 1e-9);
    }
    assert!((2..=8).contains(&points), "{points} contacts");
    assert!(world.solver_stats().warnings().is_empty());
}

/// Friction on a corner of a thin, tilted bar either stops it or pushes
/// straight against the sliding that is left, although the bar gives way much
/// more easily in one direction than in the other.
#[test]
fn friction_on_a_thin_bar_is_exact() {
    for friction in [0.5, 5.] {
        let mut world = World::new([0.; 3]);
        world.set_mesh_plane_corners(true);
        world.add(Body::plane([0., 0., 1.], 0.));
        let h = [0.5, 0.005, 0.005];
        let mut body = block(h, 1.);
        // First rolled by 0.2 about its length, then tilted by 0.3 and turned
        // by 0.5 about the vertical.
        let (roll, tilt) = (0.2_f64, 0.3_f64);
        let ((a, b), (c, d)) = ((0.5 * tilt).sin_cos(), (0.5 * roll).sin_cos());
        let (e, f) = 0.25_f64.sin_cos();
        let [w, x, y, z] = [b * d, b * c, a * d, -a * c];
        body.orientation = [f * w - e * z, f * x - e * y, f * y + e * x, f * z + e * w];
        let across = h[1] * roll.sin() + h[2] * roll.cos();
        body.position = [0., 0., h[0] * tilt.sin() + across * tilt.cos()];
        body.velocity = [0.3, 0.2, -1.];
        world.add(body);
        let law = |_: &physis_sim::contact::ContactPoint| PairMaterial {
            friction: Some(friction),
            restitution: Some(0.),
            ..PairMaterial::default()
        };
        let (_, events) = world.step_with(1e-6, &law).unwrap();
        let stats = world.solver_stats();
        assert!(stats.warnings().is_empty());
        // The general friction step needs 240 sweeps for the second case.
        assert!(stats.velocity_sweeps < 30, "{}", stats.velocity_sweeps);
        let [event] = events.as_slice() else {
            panic!("one corner lands, not {}", events.len());
        };
        let left = event.sliding_after();
        let push = event.friction_impulse();
        let limit = friction * event.normal_impulse();
        if friction > 1. {
            assert!(norm(left) < 1e-9 && norm(push) < limit);
        } else {
            assert!(norm(left) > 0.1);
            assert!((norm(push) - limit).abs() < 1e-12);
            assert!((dot(push, left) + norm(push) * norm(left)).abs() < 1e-12);
        }
    }
}
