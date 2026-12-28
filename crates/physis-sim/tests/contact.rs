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

fn triangle() -> Mesh {
    Mesh::from_obj("v 0 -3 -3\nv 0 3 -3\nv 0 0 3\nf 1 2 3\n").unwrap()
}

fn prism() -> Mesh {
    Mesh::from_obj(include_str!("../../../examples/simulation/prism.obj")).unwrap()
}

#[test]
fn moving_triangle_and_sphere_exchange_momentum() {
    let mut world = free();
    let mut mesh = Body::moving_mesh(triangle(), 2.);
    mesh.velocity = [-1., 0., 0.];
    mesh.restitution = 1.;
    world.add(mesh);
    world.add(ball(-2., 3., 1.));
    world.step(0.5).unwrap();
    let (mesh, sphere) = (&world.bodies()[0], &world.bodies()[1]);
    let (u, v) = (mesh.velocity[0], sphere.velocity[0]);
    near(u, 5. / 3., 1e-11);
    near(v, -7. / 3., 1e-11);
    near(2. * u + v, 1., 1e-11);
    near(2. * u * u + v * v, 11., 1e-11);
    // Contact at t=.375 after both bodies travel.
    near(mesh.position[0], -0.375 + 0.125 * u, 1e-10);
    near(sphere.position[0], -0.875 + 0.125 * v, 1e-10);
}

#[test]
fn fast_moving_surface_cannot_skip_small_fixed_sphere() {
    let mut world = free();
    let mut sphere = Body::sphere([0.; 3], 0.01, 0.);
    sphere.restitution = 1.;
    world.add(sphere);
    let mut mesh = Body::moving_mesh(triangle(), 1.);
    mesh.position[0] = -4.784;
    mesh.velocity[0] = 400.;
    mesh.restitution = 1.;
    world.add(mesh);
    let step = world.step(0.025).unwrap();
    assert_eq!(step.contacts, 1);
    near(world.bodies()[1].position[0], -0.01 - (10. - 4.774), 1e-9);
    near(world.bodies()[1].velocity[0], -400., 1e-9);
}

#[test]
fn off_center_hit_conserves_angular_momentum_and_energy() {
    let mut world = free();
    let mut mesh = Body::moving_mesh(triangle(), 2.);
    mesh.mesh_inertia = Some(2.);
    mesh.restitution = 1.;
    mesh.friction = 0.;
    let mut sphere = ball(-2., 3., 1.);
    sphere.position[1] = 1.;
    world.add(sphere);
    world.add(mesh);
    world.step(0.51).unwrap();
    let (sphere, mesh) = (&world.bodies()[0], &world.bodies()[1]);
    near(sphere.velocity[0], 0., 1e-10);
    near(mesh.velocity[0], 1.5, 1e-10);
    near(mesh.angular_velocity[2], -1.5, 1e-10);
    let angular = 2. * mesh.angular_velocity[2] - sphere.position[1] * sphere.velocity[0];
    near(angular, -3., 1e-10);
    near(
        mesh.velocity[0].powi(2) + mesh.angular_velocity[2].powi(2),
        4.5,
        1e-10,
    );
    let point = mesh.world_point([0., 1., 0.]);
    near(point[0] - mesh.position[0], 0.015_f64.sin(), 1e-10);
    near(point[1], 0.015_f64.cos(), 1e-10);
}

#[test]
fn spinning_surface_hits_a_stationary_sphere() {
    let mut world = free();
    let mut mesh = Body::moving_mesh(triangle(), 2.);
    mesh.mesh_inertia = Some(2.);
    mesh.angular_velocity = [0., 0., 2.];
    mesh.friction = 0.;
    mesh.restitution = 1.;
    world.add(mesh);
    let mut b = ball(-1., 0., 1.);
    b.position[1] = 1.;
    world.add(b);
    let step = world.step(0.25).unwrap();
    assert!(step.contacts > 0);
    let (mesh, b) = (&world.bodies()[0], &world.bodies()[1]);
    assert!(b.velocity[0] < -1.);
    for axis in 0..3 {
        near(2. * mesh.velocity[axis] + b.velocity[axis], 0., 1e-10);
    }
    let energy = mesh.velocity.iter().map(|x| x * x).sum::<f64>()
        + mesh.angular_velocity.iter().map(|x| x * x).sum::<f64>()
        + b.velocity.iter().map(|x| x * x).sum::<f64>() * 0.5;
    near(energy, 4., 1e-10);
}

#[test]
fn translating_prisms_exchange_velocities_along_face_normal() {
    let mut world = free();
    for sign in [-1., 1.] {
        let mut b = Body::moving_mesh(prism(), 1.);
        b.velocity[2] = -100. * sign;
        b.position[2] = 3.251 * sign;
        b.restitution = 1.;
        world.add(b);
    }
    let report = world.step(0.05).unwrap();
    assert_eq!(report.contacts, 1);
    for (b, sign) in world.bodies().iter().zip([-1., 1.]) {
        near(b.velocity[2], 100. * sign, 1e-10);
        near(b.position[2], sign * (0.5 + 5. - 2.751), 1e-9);
    }
}

#[test]
fn moving_convex_mesh_resting_on_box_and_floor() {
    for base in [
        Body::plane([0., 0., 1.], 0.),
        Body::cuboid([0., 0., -0.5], [2., 2., 0.5], 0.),
    ] {
        let mut world = World::new([0., 0., -9.81]);
        let mut b = Body::moving_mesh(prism(), 3.);
        b.position[2] = 1.7;
        world.add(b);
        world.add(base);
        world.step(1.).unwrap();
        near(world.bodies()[0].position[2], 0.5, 1e-10);
        near(world.bodies()[0].velocity[2], 0., 1e-10);
    }
}

#[test]
fn mesh_pair_guards_fail_before_advancing() {
    let mut world = free();
    world.add(Body::moving_mesh(triangle(), 1.));
    let mut other = Body::moving_mesh(prism(), 1.);
    other.position[2] = 5.;
    world.add(other);
    assert!(world.step(0.1).unwrap_err().contains("closed convex"));
    *world.body_mut(0).unwrap() = Body::moving_mesh(prism(), 2.);
    world.body_mut(0).unwrap().mesh_inertia = Some(1.);
    assert!(world.step(0.1).unwrap_err().contains("locked rotation"));
    world.body_mut(0).unwrap().mesh_inertia = Some(-1.);
    assert!(
        world
            .step(0.1)
            .unwrap_err()
            .contains("positive finite mesh inertia")
    );
    assert_eq!(world.time(), 0.);
    near(world.bodies()[1].position[2], 5., 0.);
}

#[test]
fn box_inside_prism_bounds_but_outside_the_diagonal_face_stays_clear() {
    let mut world = free();
    let mut mesh = Body::moving_mesh(prism(), 1.);
    mesh.velocity[0] = 0.1;
    world.add(mesh);
    world.add(Body::cuboid([0.8, 0.6, 0.], [0.05; 3], 0.));
    let step = world.step(0.1).unwrap();
    assert_eq!(step.contacts, 0);
    near(world.bodies()[0].position[0], 0.01, 1e-12);
}

#[test]
fn concave_solid_rejects_polytope_pairs_before_motion() {
    // A cube with one face replaced by an inward pyramid.
    let mesh = Mesh::from_obj(
        "
        v -1 -1 -1
        v 1 -1 -1
        v 1 1 -1
        v -1 1 -1
        v -1 -1 1
        v 1 -1 1
        v 1 1 1
        v -1 1 1
        v 0 0 0
        f 4 3 2 1
        f 1 2 6 5
        f 2 3 7 6
        f 3 4 8 7
        f 4 1 5 8
        f 5 6 9
        f 6 7 9
        f 7 8 9
        f 8 5 9",
    )
    .unwrap();
    mesh.validate_solid().unwrap();
    let mut world = free();
    world.add(Body::moving_mesh(mesh, 1.));
    world.add(Body::cuboid([0., 0., 3.], [0.1; 3], 0.));
    assert!(world.step(0.1).unwrap_err().contains("convex solids"));
    assert_eq!(world.time(), 0.);
}
