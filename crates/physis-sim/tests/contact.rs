use physis_sim::{
    contact::{Body, World},
    geometry::Mesh,
};

fn near(a: f64, b: f64, tolerance: f64) {
    assert!((a - b).abs() <= tolerance, "{a} != {b}");
}

fn free() -> World {
    World::new([0.; 3])
}

fn ball(x: f64, speed: f64, mass: f64) -> Body {
    let mut b = Body::sphere([x, 0., 0.], 0.5, mass);
    b.velocity[0] = speed;
    b.restitution = 1.;
    b
}

#[test]
fn free_fall_matches_ballistics() {
    let mut w = World::new([0., 0., -10.]);
    w.add(ball(0., 3., 1.));
    w.step(0.25).unwrap();
    assert_eq!(w.bodies()[0].position, [0.75, 0., -0.3125]);
    assert_eq!(w.bodies()[0].velocity, [3., 0., -2.5]);
    assert_eq!(w.time(), 0.25);
}

#[test]
fn unequal_elastic_masses_match_analytic_impact() {
    let mut w = free();
    w.add(ball(-1., 3., 2.));
    w.add(ball(1., -1., 1.));
    let report = w.step(0.5).unwrap();
    assert!(report.contacts > 0);
    let (a, b) = (w.bodies()[0].velocity[0], w.bodies()[1].velocity[0]);
    near(a, 1. / 3., 1e-12);
    near(b, 13. / 3., 1e-12);
    near(2. * a + b, 5., 1e-12);
    near(2. * a * a + b * b, 19., 1e-12);
}

#[test]
fn simultaneous_elastic_impacts_are_symmetric() {
    let mut w = free();
    w.add(ball(0., 0., 1.));
    w.add(ball(1., -1., 1.));
    w.add(ball(-1., 1., 1.));
    w.step(0.1).unwrap();
    for (b, v) in w.bodies().iter().zip([0., 1., -1.]) {
        near(b.velocity[0], v, 1e-10);
    }
}

#[test]
fn inelastic_impulse_obeys_coulomb_limit_and_spins_a_sphere() {
    let mut w = free();
    let mut b = ball(0., 4., 2.);
    b.velocity[2] = -1.;
    // With e = 0 and mu = 0.5, the normal impulse is 2 N s, giving 1 N s
    // tangential impulse. For a half-metre sphere I = 0.2 kg m².
    w.add(Body::plane([0., 0., 1.], -0.5));
    w.add(b);
    w.step(0.01).unwrap();
    let b = &w.bodies()[1];
    near(b.velocity[0], 3.5, 1e-12);
    near(b.velocity[2], 0., 1e-12);
    near(b.angular_velocity[1], 2.5, 1e-12);
    // The separating contact must not reapply friction without normal force.
    w.step(0.2).unwrap();
    near(w.bodies()[1].velocity[0], 3.5, 1e-12);
}

#[test]
fn oblique_plane_changes_only_normal_velocity_without_friction() {
    let mut w = free();
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let mut floor = Body::plane([0., h, h], -0.5);
    floor.friction = 0.;
    floor.restitution = 1.;
    let mut b = ball(0., 3., 1.);
    b.velocity[2] = -2.;
    w.add(b);
    w.add(floor);
    w.step(0.02).unwrap();
    for (v, expected) in w.bodies()[0].velocity.into_iter().zip([3., 2., 0.]) {
        near(v, expected, 1e-12);
    }
}

#[test]
fn high_speed_sphere_does_not_skip_thin_wall() {
    let mut w = free();
    let mut wall = Body::cuboid([0.; 3], [0.00001, 1., 1.], 0.);
    wall.restitution = 0.8;
    w.add(wall);
    w.add(ball(-11., 2000., 1.));
    let report = w.step(0.01).unwrap();
    assert!(report.substeps > 100);
    near(w.bodies()[1].velocity[0], -1600., 1e-10);
    assert!(w.bodies()[1].position[0] < -0.5);
    assert_eq!(w.bodies()[0].position, [0.; 3]);
}

#[test]
fn fixed_mesh_stops_incoming_sphere_on_either_side() {
    let mesh = Mesh::from_obj("v 0 -3 -3\nv 0 3 -3\nv 0 0 3\nf 1 2 3\n").unwrap();
    for sign in [-1., 1.] {
        let mut w = free();
        let mut surface = Body::mesh(mesh.clone());
        surface.restitution = 1.;
        surface.position[0] = 0.25;
        w.add(surface);
        w.add(ball(0.25 + sign * 2., -sign * 10., 1.));
        w.step(0.3).unwrap();
        near(w.bodies()[1].velocity[0], sign * 10., 1e-12);
        assert!(sign * (w.bodies()[1].position[0] - 0.25) > 0.5);
    }
}

#[test]
fn overlapping_sphere_leaves_box_without_injected_energy() {
    let mut w = free();
    w.add(ball(0.8, 0., 1.));
    w.add(Body::cuboid([0.; 3], [1.; 3], 3.));
    w.step(0.02).unwrap();
    let (a, b) = (&w.bodies()[0], &w.bodies()[1]);
    near(a.position[0] - b.position[0], 1.5, 1e-12);
    near(a.position[0] + 3. * b.position[0], 0.8, 1e-12);
    assert_eq!(a.velocity, [0.; 3]);
    assert_eq!(b.velocity, [0.; 3]);
}

#[test]
fn boxes_remain_stacked_under_gravity() {
    let mut w = World::new([0., 0., -9.81]);
    w.add(Body::plane([0., 0., 1.], 0.));
    for i in 0..4 {
        w.add(Body::cuboid([0., 0., i as f64 + 0.5], [0.5; 3], 1.));
    }
    for _ in 0..60 {
        w.step(1. / 60.).unwrap();
    }
    for (i, b) in w.bodies()[1..].iter().enumerate() {
        near(b.position[2], i as f64 + 0.5, 1e-5);
        near(b.velocity[2], 0., 1e-4);
    }
}

#[test]
fn errors_leave_all_bodies_and_time_unchanged() {
    let mut w = free();
    w.add(ball(-2., 1., 1.));
    w.add(ball(0., 1., 1.));
    for dt in [0., -1., f64::NAN, f64::MAX] {
        assert!(w.step(dt).is_err());
    }
    w.body_mut(1).unwrap().mass = -0.01;
    assert!(w.step(0.1).is_err());
    w.body_mut(1).unwrap().mass = 1.;
    w.body_mut(1).unwrap().restitution = f64::NAN;
    assert!(w.step(0.1).is_err());
    assert_eq!(w.time(), 0.);
    assert_eq!(w.bodies()[0].position[0], -2.);
}

#[test]
fn impact_time_against_thin_mesh_matches_reflected_trajectory() {
    let mesh = Mesh::from_obj("v 0 -3 -3\nv 0 3 -3\nv 0 0 3\nf 1 2 3\n").unwrap();
    let mut w = free();
    let mut wall = Body::mesh(mesh);
    wall.restitution = 1.;
    w.add(wall);
    let speed = 4175.;
    let x0 = -7.791;
    let dt = 0.005;
    w.add(ball(x0, speed, 1.));
    let hit_time = (-0.5 - x0) / speed;
    let report = w.step(dt).unwrap();
    assert_eq!(report.contacts, 1);
    near(
        w.bodies()[1].position[0],
        -0.5 - speed * (dt - hit_time),
        2e-10,
    );
    near(w.bodies()[1].velocity[0], -speed, 2e-10);
}

#[test]
fn many_pairs_resolve_independently_in_a_single_call() {
    let mut w = free();
    // Many x intervals overlap. Only spheres in the same lane collide.
    for lane in 0..64 {
        for sign in [-1., 1.] {
            let mut sphere = ball(sign * 2., -sign * 5., 1.);
            sphere.position[1] = (lane % 8) as f64 * 2.;
            sphere.position[2] = (lane / 8) as f64 * 2.;
            w.add(sphere);
        }
    }
    let report = w.step(0.6).unwrap();
    assert_eq!(report.contacts, 64);
    for (index, b) in w.bodies().iter().enumerate() {
        let sign = if index % 2 == 0 { -1. } else { 1. };
        near(b.position[0], sign * 2., 1e-10);
        near(b.velocity[0], sign * 5., 1e-10);
    }
}

#[test]
fn elastic_gravitational_bounce_recovers_its_release_height() {
    let mut w = World::new([0., 0., -9.81]);
    let mut floor = Body::plane([0., 0., 1.], 0.);
    floor.restitution = 1.;
    w.add(floor);
    let mut b = ball(0., 0., 1.);
    b.position[2] = 1.73;
    w.add(b);
    w.step(2. * (2. * 1.23_f64 / 9.81).sqrt()).unwrap();
    near(w.bodies()[1].position[2], 1.73, 1e-10);
    near(w.bodies()[1].velocity[2], 0., 1e-10);
}
