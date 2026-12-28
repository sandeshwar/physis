use physis_sim::contact::{Body, World};

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{actual} vs {expected}"
    );
}

fn orbit() -> World {
    let mut w = World::new([0.; 3]);
    let pivot = w.add(Body::sphere([0.; 3], 0.1, 0.));
    let mut sat = Body::sphere([1., 0., 0.], 0.1, 1.);
    sat.velocity = [0., 1., 0.];
    let b = w.add(sat);
    w.add_link(pivot, b, 1., None).unwrap();
    w
}

#[test]
fn pendulum_in_zero_gravity_preserves_energy_angular_momentum_and_length() {
    let mut w = orbit();
    for _ in 0..100 {
        w.step(0.1).unwrap();
        let b = &w.bodies()[1];
        let [x, y, _] = b.position;
        let [u, v, _] = b.velocity;
        close(x * x + y * y, 1., 1e-11);
        close(u * u + v * v, 1., 1e-10);
        close(x * v - y * u, 1., 1e-10);
        close(u * x + v * y, 0., 1e-10);
        close(y, w.time().sin(), 3e-5);
    }
}

#[test]
fn free_pair_transfers_a_contact_impulse_through_the_rod() {
    let mut w = World::new([0.; 3]);
    for (x, v) in [(0., 0.), (1., 0.), (-1., 2.)] {
        let mut b = Body::sphere([x, 0., 0.], 0.1, 1.);
        b.restitution = 1.;
        b.velocity[0] = v;
        w.add(b);
    }
    w.add_link(0, 1, 1., None).unwrap();
    assert!(w.step(0.5).unwrap().contacts > 0);
    for (b, u) in w.bodies().iter().zip([4. / 3., 4. / 3., -2. / 3.]) {
        close(b.velocity[0], u, 1e-10);
    }
    close(
        w.bodies()[1].position[0] - w.bodies()[0].position[0],
        1.,
        1e-10,
    );
}

#[test]
fn broken_rod_caps_impulse_and_cannot_rejoin() {
    let mut w = World::new([0.; 3]);
    let mut a = Body::sphere([0.; 3], 0.1, 1.);
    a.velocity[0] = -2.;
    w.add(a);
    w.add(Body::sphere([1., 0., 0.], 0.1, 1.));
    w.add_link(0, 1, 1., Some(0.25)).unwrap();
    w.step(0.2).unwrap();
    assert!(w.links()[0].broken);
    w.step(0.2).unwrap();
    close(w.bodies()[0].velocity[0], -1.75, 1e-12);
    close(w.bodies()[1].velocity[0], -0.25, 1e-12);
    close(
        w.bodies()[1].position[0] - w.bodies()[0].position[0],
        1.6,
        1e-11,
    );
}

fn bridge(limit: Option<f64>) -> World {
    let mut w = World::new([0., 0., -9.81]);
    w.add(Body::sphere([-0.8, 0., 2.2], 0.12, 0.));
    w.add(Body::sphere([0.8, 0., 2.2], 0.12, 0.));
    let mut centre = Body::sphere([0., 0., 1.6], 0.18, 1.);
    centre.restitution = 0.25;
    centre.friction = 0.;
    w.add(centre);
    let mut load = Body::sphere([0., 0., 3.], 0.18, 2.);
    load.velocity[2] = -3.;
    load.restitution = 0.25;
    load.friction = 0.;
    w.add(load);
    w.add(Body::plane([0., 0., 1.], 0.));
    for i in 0..2 {
        w.add_link(i, 2, 1., limit).unwrap();
    }
    w
}

#[test]
fn bridge_survives_gravity_then_breaks_on_impact() {
    for n in [40, 120, 400] {
        let mut weak = bridge(Some(1.2));
        let mut strong = bridge(None);
        for frame in 1..=n {
            weak.step(1. / f64::from(n)).unwrap();
            strong.step(1. / f64::from(n)).unwrap();
            if frame <= n / 5 {
                assert!(weak.links().iter().all(|l| !l.broken));
            }
        }
        assert!(weak.links().iter().all(|l| l.broken));
        assert!(strong.links().iter().all(|l| !l.broken));
        close(strong.bodies()[2].position[2], 1.6, 1e-9);
        assert!(weak.bodies()[2].position[2] < 0.5);
    }
}

#[test]
fn incompatible_contacts_cannot_be_hidden_by_link_projection() {
    let mut w = World::new([0.; 3]);
    w.add(Body::sphere([0.; 3], 0.3, 0.));
    w.add(Body::sphere([0., 0., 0.4], 0.2, 1.));
    assert!(w.add_link(0, 1, 0.4, None).is_err());
    w.body_mut(1).unwrap().position[2] = 0.8;
    w.add_link(0, 1, 0.8, None).unwrap();
    // The ball cannot reach the free side of this wall from its anchor.
    w.add(Body::plane([0., 0., 1.], 0.8));
    assert!(w.step(0.01).is_err());
    assert_eq!(w.time(), 0.);
    assert_eq!(w.bodies()[1].position[2], 0.8);
}

#[test]
fn invalid_links_and_failed_steps_do_not_modify_state() {
    let mut w = orbit();
    for (i, j, length, limit) in [
        (0, 0, 1., None),
        (0, 2, 1., None),
        (1, 0, 1., None),
        (0, 1, 1., Some(-0.1)),
    ] {
        assert!(w.add_link(i, j, length, limit).is_err());
    }
    w.body_mut(1).unwrap().position[0] = 3.;
    assert!(w.step(0.1).is_err());
    assert_eq!(w.time(), 0.);
    assert_eq!(w.links().len(), 1);
    let mut b = bridge(Some(1.2));
    assert!(b.step(1e15).is_err());
    assert!(b.links().iter().all(|l| !l.broken));
    assert_eq!(b.time(), 0.);
}

/// H. Kater, "An account of experiments for determining the length of the
/// pendulum vibrating seconds in the latitude of London", Phil. Trans.
/// R. Soc. 108 (1818). Equivalent simple length rounded to 0.994 m.
/// A seconds pendulum takes one second per half swing. This compares the
/// period against the measured length using approximate London gravity.
/// It does not model the compound instrument or its air corrections.
#[test]
fn london_seconds_pendulum_matches_the_observed_period() {
    let length = 0.994;
    let mut world = World::new([0., 0., -9.812]);
    world.add(Body::sphere([0.; 3], 0.01, 0.));
    let mut bob = Body::sphere([0., 0., -length], 0.01, 1.);
    bob.velocity = [0.02, 0., 0.];
    world.add(bob);
    world.add_link(0, 1, length, None).unwrap();
    let dt = 0.002;
    let mut last = 0.;
    let mut crossings = Vec::new();
    for _ in 0..10200 {
        world.step(dt).unwrap();
        let x = world.bodies()[1].position[0];
        if last < 0. && x >= 0. {
            crossings.push(world.time() - dt * x / (x - last));
        }
        last = x;
    }
    assert_eq!(crossings.len(), 10);
    let period = crossings[9] / 10.;
    println!("Measured period 2 s, numerical period {period:.9} s");
    close(period, 2., 0.001);
}
