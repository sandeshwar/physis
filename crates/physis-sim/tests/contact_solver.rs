use physis_sim::contact::{Body, World};
fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-9, "{x} != {y}");
}

#[test]
fn sweep_works_on_all_axes_and_accounts_for_fixed_planes() {
    for k in 0..3 {
        let mut w = World::new([0.; 3]);
        w.add(Body::plane([0., 0., 1.], -1.));
        for i in 0..512 {
            let mut p = [0.; 3];
            p[k] = i as f64;
            w.add(Body::sphere(p, 0.25, 1.));
        }
        assert_eq!(w.step(0.001).unwrap().contacts, 0);
        let stats = w.solver_stats();
        assert_eq!(stats.sweep_pairs, 1024);
        assert_eq!(stats.candidate_pairs, 1024);
    }
}

#[test]
fn remaining_axes_prune_most_pairs_in_a_square_grid() {
    let mut w = World::new([0.; 3]);
    for i in 0..256 {
        w.add(Body::sphere(
            [(i % 16) as f64, (i / 16) as f64, 0.],
            0.25,
            1.,
        ));
    }
    w.step(0.001).unwrap();
    assert!(w.solver_stats().sweep_pairs > 0);
    assert_eq!(w.solver_stats().candidate_pairs, 0);
}

#[test]
fn persistent_support_impulses_reduce_iterations_and_are_invalidated() {
    let mut w = World::new([0., 0., -9.81]);
    w.add(Body::plane([0., 0., 1.], 0.));
    for i in 0..8 {
        w.add(Body::cuboid([0., 0., i as f64 + 0.5], [0.5; 3], 1.));
    }
    for _ in 0..50 {
        w.step(1. / 240.).unwrap();
    }
    let stats = w.solver_stats();
    assert_eq!(stats.warm_starts, 8);
    assert!(stats.velocity_sweeps <= 4);
    near(w.bodies()[8].velocity[2], 0.);
    assert!((w.bodies()[8].position[2] - 7.5).abs() < 1e-5);
    assert!(w.step(-1.).is_err());
    assert_eq!(stats, w.solver_stats());
    let mut cold = w.clone();
    cold.body_mut(1).unwrap();
    w.step(1. / 240.).unwrap();
    cold.step(1. / 240.).unwrap();
    assert_eq!(cold.solver_stats().warm_starts, 0);
    assert!(cold.solver_stats().velocity_sweeps > w.solver_stats().velocity_sweeps);
    w.gravity = [0.; 3];
    w.step(1. / 240.).unwrap();
    assert_eq!(w.solver_stats().warm_starts, 0);
    for b in w.bodies() {
        near(b.velocity[2], 0.);
    }
}

#[test]
fn slider_projects_only_transverse_motion_preserving_linear_momentum() {
    let mut w = World::new([0.; 3]);
    let mut a = Body::sphere([0.; 3], 0.1, 2.);
    let mut b = Body::sphere([0., 0., 2.], 0.1, 1.);
    a.velocity = [1., 1., 1.];
    b.velocity = [-1., -1., -2.];
    w.add(a);
    w.add(b);
    w.add_slider(0, 1, [2., 2., 0.], None).unwrap();
    w.step(0.5).unwrap();
    for (b, v) in w.bodies().iter().zip([1., -1.]) {
        near(b.velocity[2], 0.);
        near(b.velocity[0], v);
        near(b.position[0], 0.5 * v);
        near(b.position[1], 0.5 * v);
    }
}

#[test]
fn stops_act_in_both_directions_and_release_when_gravity_reverses() {
    let mut w = World::new([0., 0., -4.]);
    w.add(Body::sphere([0.; 3], 0.1, 0.));
    w.add(Body::sphere([1., 0., 0.], 0.1, 1.));
    w.add_slider(0, 1, [0., 0., 1.], Some([-0.5, 0.25]))
        .unwrap();
    w.step(0.6).unwrap();
    near(w.bodies()[1].position[2], -0.5);
    near(w.bodies()[1].velocity[2], 0.);
    w.gravity = [0., 0., 4.];
    w.step(0.25).unwrap();
    near(w.bodies()[1].position[2], -0.375);
    near(w.bodies()[1].velocity[2], 1.);
    w.step(0.6).unwrap();
    near(w.bodies()[1].position[2], 0.25);
    near(w.bodies()[1].velocity[2], 0.);
}

#[test]
fn slider_and_rod_act_together() {
    let mut w = World::new([0., 0., -2.]);
    w.add(Body::sphere([0.; 3], 0.1, 0.));
    w.add(Body::sphere([1., 0., 0.], 0.1, 1.));
    w.add(Body::sphere([1., 0., -1.], 0.1, 1.));
    w.add_slider(0, 1, [0., 0., 1.], Some([-0.25, 0.25]))
        .unwrap();
    w.add_link(1, 2, 1., None).unwrap();
    w.step(0.8).unwrap();
    near(w.bodies()[1].position[2], -0.25);
    near(w.bodies()[2].position[2], -1.25);
    near(w.bodies()[2].velocity[2], 0.);
}

#[test]
fn invalid_or_incompatible_sliders_are_transactional() {
    let mut w = World::new([0.; 3]);
    w.add(Body::sphere([0.; 3], 0.1, 0.));
    w.add(Body::sphere([1., 0., 0.], 0.1, 1.));
    w.add(Body::plane([0., 0., 1.], 1.));
    for (i, j, axis, limits) in [
        (0, 0, [1.; 3], None),
        (0, 9, [1.; 3], None),
        (1, 2, [1.; 3], None),
        (0, 1, [0.; 3], None),
        (0, 1, [f64::NAN; 3], None),
        (0, 1, [1.; 3], Some([0.1, 1.])),
        (0, 1, [1.; 3], Some([0., 0.])),
    ] {
        assert!(w.add_slider(i, j, axis, limits).is_err());
    }
    assert!(w.sliders().is_empty());
    w.add_slider(0, 1, [1., 0., 0.], None).unwrap();
    assert!(w.add_slider(1, 0, [0., 1., 0.], None).is_err());
    assert!(w.step(0.01).is_err());
    assert_eq!(w.time(), 0.);
    assert_eq!(w.bodies()[1].position, [1., 0., 0.]);
}

#[test]
fn sphere_stack_at_decimal_coordinates_keeps_stationary_supports() {
    let mut w = World::new([0., 0., -9.81]);
    for i in 0..4 {
        let mut b = Body::sphere([0., 0., 0.1 + 0.2 * i as f64], 0.1, 1.);
        b.friction = 0.;
        w.add(b);
    }
    w.add(Body::plane([0., 0., 1.], 0.));
    for _ in 0..100 {
        w.step(1. / 240.).unwrap();
    }
    let stats = w.solver_stats();
    assert_eq!(stats.warm_starts, 4);
    assert!(stats.position_sweeps <= 4);
    for (i, b) in w.bodies()[..4].iter().enumerate() {
        near(b.position[2], 0.1 + 0.2 * i as f64);
        near(b.velocity[2], 0.);
    }
    // A new direction of gravity must not leave a fictitious support.
    w.gravity = [0., 0., 9.81];
    let dt = 1. / 240.;
    w.step(dt).unwrap();
    near(w.bodies()[0].position[2], 0.1 + 0.5 * 9.81 * dt * dt);
    near(w.bodies()[0].velocity[2], 9.81 * dt);
}
