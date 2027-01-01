use physis_sim::contact::{
    Body, ContactEvent, ContactPoint, InertiaTensor, PairMaterial, RestitutionMode, SolverSettings,
    World,
};
use physis_sim::geometry::Mesh;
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

#[test]
fn solver_reports_convergence_residuals_and_iteration_counts() {
    let mut w = World::new([0., 0., -9.81]);
    w.add(Body::plane([0., 0., 1.], 0.));
    w.add(Body::sphere([0., 0., 0.5], 0.5, 1.));
    assert_eq!(w.solver_settings(), SolverSettings::default());
    w.step(1. / 60.).unwrap();
    let stats = w.solver_stats();
    assert!(stats.velocity_sweeps > 0 && stats.position_sweeps > 0);
    assert!(stats.velocity_converged);
    assert!(stats.position_converged);
    assert_eq!(stats.velocity_cap_hits, 0);
    assert_eq!(stats.position_cap_hits, 0);
    assert!(stats.velocity_residual <= 1e-12);
    assert!(stats.position_residual <= 1e-12);
    assert!(stats.contact_points >= 2);
    assert_eq!(stats.angular_residual, 0.);
    assert!(!stats.truncated());
    assert!(stats.warnings().is_empty());
    // Failed steps do not overwrite diagnostics, matching prior behavior.
    assert!(w.step(-1.).is_err());
    assert_eq!(stats, w.solver_stats());
}

#[test]
fn exhausted_position_budget_reports_cap_hit_and_residual() {
    let overlapping = || {
        let mut w = World::new([0.; 3]);
        w.add(Body::plane([0., 0., 1.], 0.));
        w.add(Body::cuboid([0., 0., 0.4], [0.5; 3], 1.));
        w
    };
    let mut capped = overlapping();
    capped
        .set_solver_settings(SolverSettings {
            position_sweeps: Some(1),
            ..Default::default()
        })
        .unwrap();
    let step = capped.step(1. / 240.).unwrap();
    let stats = capped.solver_stats();
    assert!(step.position_cap_hits >= 1);
    assert_eq!(stats.position_cap_hits, step.position_cap_hits);
    assert!(!stats.position_converged);
    assert!(stats.position_residual > 1e-12);
    assert!(stats.max_penetration > 0.);
    assert!(stats.truncated());
    assert!(!stats.warnings().is_empty());
    assert!(stats.velocity_converged);
    for body in capped.bodies() {
        assert!(body.position.iter().all(|v| v.is_finite()));
    }

    let mut converged = overlapping();
    converged.step(1. / 240.).unwrap();
    let stats = converged.solver_stats();
    assert!(stats.position_converged);
    assert_eq!(stats.position_cap_hits, 0);
    assert!(stats.position_residual <= 1e-12);
}

#[test]
fn exhausted_velocity_budget_reports_cap_hit_and_residual() {
    let sphere = || {
        let mut w = World::new([0., 0., -9.81]);
        w.add(Body::plane([0., 0., 1.], 0.));
        let mut b = Body::sphere([0., 0., 0.5], 0.5, 1.);
        b.velocity = [0.2, 0., 0.];
        w.add(b);
        w
    };
    let mut capped = sphere();
    capped
        .set_solver_settings(SolverSettings {
            velocity_sweeps: Some(1),
            ..Default::default()
        })
        .unwrap();
    let step = capped.step(1. / 60.).unwrap();
    let stats = capped.solver_stats();
    assert!(step.velocity_cap_hits >= 1);
    assert_eq!(stats.velocity_cap_hits, step.velocity_cap_hits);
    assert!(!stats.velocity_converged);
    assert!(stats.velocity_residual > 1e-12);
    assert!(stats.truncated());
    assert!(!stats.warnings().is_empty());
    assert!(stats.position_converged);

    let mut defaults = sphere();
    defaults.step(1. / 60.).unwrap();
    let stats = defaults.solver_stats();
    assert!(stats.velocity_converged);
    assert_eq!(stats.velocity_cap_hits, 0);
}

#[test]
fn solver_settings_validate_and_reject_zero_budgets() {
    let mut w = World::new([0.; 3]);
    assert_eq!(w.restitution_mode(), RestitutionMode::VelocityTarget);
    assert!(!w.contact_manifolds());
    assert_eq!(w.solver_settings(), SolverSettings::default());
    for settings in [
        SolverSettings {
            position_sweeps: Some(0),
            ..Default::default()
        },
        SolverSettings {
            velocity_sweeps: Some(0),
            ..Default::default()
        },
    ] {
        assert!(w.set_solver_settings(settings).is_err());
        assert_eq!(w.solver_settings(), SolverSettings::default());
    }
}

#[test]
fn pair_material_overrides_restitution_and_friction() {
    let collision = |override_: Option<PairMaterial>| {
        let mut w = World::new([0.; 3]);
        for (x, v) in [(-0.6, 1.), (0.6, -1.)] {
            let mut b = Body::sphere([x, 0., 0.], 0.5, 1.);
            b.velocity[0] = v;
            b.restitution = 0.;
            b.friction = 0.;
            w.add(b);
        }
        if let Some(material) = override_ {
            w.set_pair_material(0, 1, material).unwrap();
            assert_eq!(w.pair_material(1, 0), Some(material));
        }
        w.step(0.5).unwrap();
        (w.bodies()[0].velocity[0], w.bodies()[1].velocity[0])
    };
    let (left, right) = collision(None);
    near(left, 0.);
    near(right, 0.);
    let elastic = PairMaterial {
        restitution: Some(1.),
        friction: Some(0.5),
        ..Default::default()
    };
    let (left, right) = collision(Some(elastic));
    near(left, -1.);
    near(right, 1.);
    // An explicit empty override leaves combined body coefficients intact.
    let (left, right) = collision(Some(PairMaterial::default()));
    near(left, 0.);
    near(right, 0.);
}

#[test]
fn pair_material_override_applies_friction_and_rolling_to_a_contact() {
    let slide = |material: Option<PairMaterial>| {
        let mut w = World::new([0., 0., -9.81]);
        w.add(Body::plane([0., 0., 1.], 0.));
        let mut b = Body::sphere([0., 0., 0.5], 0.5, 1.);
        b.friction = 0.;
        b.velocity = [1., 0., 0.];
        w.add(b);
        if let Some(material) = material {
            w.set_pair_material(0, 1, material).unwrap();
        }
        w.step(0.1).unwrap();
        let b = &w.bodies()[1];
        (b.velocity[0], b.angular_velocity[1])
    };
    let (speed, spin) = slide(None);
    near(speed, 1.);
    near(spin, 0.);
    let (speed, spin) = slide(Some(PairMaterial {
        friction: Some(0.5),
        ..Default::default()
    }));
    assert!(
        speed < 0.8,
        "friction override did not slow sliding: {speed}"
    );
    assert!(
        spin > 0.1,
        "friction override did not spin the sphere: {spin}"
    );

    let spinning = |material: Option<PairMaterial>| {
        let mut w = World::new([0., 0., -9.81]);
        w.add(Body::plane([0., 0., 1.], 0.));
        let mut b = Body::sphere([0., 0., 0.5], 0.5, 1.);
        b.friction = 0.;
        b.angular_velocity = [0., 0., 2.];
        w.add(b);
        if let Some(material) = material {
            w.set_pair_material(0, 1, material).unwrap();
        }
        w.step(0.5).unwrap();
        w.bodies()[1].angular_velocity[2]
    };
    near(spinning(None), 2.);
    let decayed = spinning(Some(PairMaterial {
        torsional_friction: Some(0.2),
        ..Default::default()
    }));
    assert!(
        decayed < 0.5,
        "torsional override did not damp spin: {decayed}"
    );
}

#[test]
fn invalid_pair_material_and_body_coefficients_are_rejected_atomically() {
    let mut w = World::new([0.; 3]);
    w.add(Body::sphere([0.; 3], 0.5, 1.));
    w.add(Body::sphere([2.; 3], 0.5, 1.));
    for material in [
        PairMaterial {
            friction: Some(-1.),
            ..Default::default()
        },
        PairMaterial {
            friction: Some(f64::NAN),
            ..Default::default()
        },
        PairMaterial {
            restitution: Some(1.1),
            ..Default::default()
        },
        PairMaterial {
            restitution: Some(f64::NAN),
            ..Default::default()
        },
        PairMaterial {
            rolling_friction: Some(-0.1),
            ..Default::default()
        },
        PairMaterial {
            torsional_friction: Some(f64::INFINITY),
            ..Default::default()
        },
    ] {
        assert!(w.set_pair_material(0, 1, material).is_err());
    }
    assert!(w.set_pair_material(0, 0, PairMaterial::default()).is_err());
    assert!(w.set_pair_material(0, 2, PairMaterial::default()).is_err());
    assert_eq!(w.pair_material(0, 1), None);
    let valid = PairMaterial {
        friction: Some(0.3),
        ..Default::default()
    };
    w.set_pair_material(0, 1, valid).unwrap();
    assert_eq!(w.pair_material(1, 0), Some(valid));
    assert_eq!(w.clear_pair_material(1, 0), Some(valid));
    assert_eq!(w.pair_material(0, 1), None);

    for bad in [-1., f64::NAN, f64::INFINITY] {
        for field in 0..2 {
            {
                let body = w.body_mut(0).unwrap();
                if field == 0 {
                    body.rolling_friction = bad;
                } else {
                    body.torsional_friction = bad;
                }
            }
            assert!(w.step(0.01).is_err());
            {
                let body = w.body_mut(0).unwrap();
                if field == 0 {
                    body.rolling_friction = 0.;
                } else {
                    body.torsional_friction = 0.;
                }
            }
        }
    }
    assert_eq!(w.time(), 0.);
}

#[test]
fn opt_in_primitive_manifolds_add_contact_patch_points() {
    let settle = |manifolds: bool| {
        let mut w = World::new([0.; 3]);
        w.add(Body::plane([0., 0., 1.], 0.));
        w.add(Body::cuboid([0., 0., 0.5], [0.5; 3], 1.));
        assert!(!w.contact_manifolds());
        w.set_contact_manifolds(manifolds);
        assert_eq!(w.contact_manifolds(), manifolds);
        let step = w.step(1e-6).unwrap();
        (w, step)
    };
    let (single, single_step) = settle(false);
    assert_eq!(single.solver_stats().contact_points, 2);
    assert_eq!(single_step.contacts, 2);
    let (patch, patch_step) = settle(true);
    assert_eq!(patch.solver_stats().contact_points, 8);
    assert_eq!(patch_step.contacts, 2);
    assert_eq!(patch.solver_stats().warm_starts, 0);
    near(patch.bodies()[1].position[2], 0.5);
    near(patch.bodies()[1].velocity[2], 0.);
    assert!(patch.solver_stats().position_converged);
    assert!(patch.solver_stats().velocity_converged);

    // A slanted plane supports an edge of the box: two contact points.
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut slanted = World::new([0.; 3]);
    slanted.add(Body::plane([s, 0., s], -s));
    slanted.add(Body::cuboid([0.; 3], [0.5; 3], 1.));
    slanted.set_contact_manifolds(true);
    slanted.step(1e-6).unwrap();
    assert_eq!(slanted.solver_stats().contact_points, 4);
    near(slanted.bodies()[1].position[2], 0.);
}

#[test]
fn opt_in_box_pair_manifold_preserves_elastic_momentum() {
    let mut w = World::new([0.; 3]);
    for (x, v) in [(-0.6, 1.), (0.6, -1.)] {
        let mut b = Body::cuboid([x, 0., 0.], [0.5; 3], 1.);
        b.velocity[0] = v;
        b.restitution = 1.;
        b.friction = 0.;
        w.add(b);
    }
    w.set_contact_manifolds(true);
    w.step(0.5).unwrap();
    near(w.bodies()[0].velocity[0], -1.);
    near(w.bodies()[1].velocity[0], 1.);
    let stats = w.solver_stats();
    assert!(stats.contact_points >= 4);
    assert!(stats.velocity_converged);
    assert!(stats.position_converged);
}

#[test]
fn impact_location_can_be_traded_for_whole_steps() {
    // The gap of 0.2 m closes at 0.1 s, in the middle of an internal step.
    let collide = |locate: bool, steps: usize| {
        let mut w = World::new([0.; 3]);
        for (x, v, mass) in [(-0.6, 1., 1.), (0.6, -1., 3.)] {
            let mut b = Body::sphere([x, 0., 0.], 0.5, mass);
            b.velocity[0] = v;
            b.restitution = 1.;
            w.add(b);
        }
        assert!(w.impact_location());
        w.set_impact_location(locate);
        assert_eq!(w.impact_location(), locate);
        for _ in 0..steps {
            w.step(0.15 / steps as f64).unwrap();
        }
        let (a, b) = (&w.bodies()[0], &w.bodies()[1]);
        // Neither choice may change momentum or energy, or leave an overlap.
        near(a.velocity[0], -2.);
        near(b.velocity[0], 0.);
        assert!(b.position[0] - a.position[0] >= 1. - 1e-9);
        a.position[0]
    };
    // Exact: 0.1 s forwards at 1 m/s, then 0.05 s back at 2 m/s.
    near(collide(true, 1), -0.6);
    // Late by less than one step, so the error shrinks with the step.
    let error = |steps| (collide(false, steps) + 0.6).abs();
    let (coarse, fine) = (error(7), error(700));
    assert!(coarse > 1e-4 && coarse < 0.15 / 7. * 3., "{coarse}");
    assert!(fine < 0.15 / 700. * 3., "{fine}");
}

#[test]
fn impulse_restitution_is_opt_in_and_preserves_elastic_momentum() {
    for mode in [RestitutionMode::VelocityTarget, RestitutionMode::Impulse] {
        let mut w = World::new([0.; 3]);
        let mut left = Body::sphere([-0.6, 0., 0.], 0.5, 1.);
        left.velocity[0] = 1.;
        left.restitution = 1.;
        w.add(left);
        let mut right = Body::sphere([0.6, 0., 0.], 0.5, 1.);
        right.velocity[0] = -1.;
        right.restitution = 1.;
        w.add(right);
        w.set_restitution_mode(mode);
        assert_eq!(w.restitution_mode(), mode);
        w.step(0.5).unwrap();
        near(w.bodies()[0].velocity[0], -1.);
        near(w.bodies()[1].velocity[0], 1.);
        let stats = w.solver_stats();
        assert!(stats.velocity_converged);
        assert!(stats.position_converged);
    }
}

#[test]
fn impulse_restitution_recovers_elastic_release_height() {
    let mut w = World::new([0., 0., -9.81]);
    let mut floor = Body::plane([0., 0., 1.], 0.);
    floor.restitution = 1.;
    w.add(floor);
    let mut b = Body::sphere([0., 0., 1.73], 0.5, 1.);
    b.restitution = 1.;
    w.add(b);
    w.set_restitution_mode(RestitutionMode::Impulse);
    w.step(2. * (2. * 1.23_f64 / 9.81).sqrt()).unwrap();
    near(w.bodies()[1].position[2], 1.73);
    near(w.bodies()[1].velocity[2], 0.);
}

#[test]
fn impulse_restitution_handles_simultaneous_contacts_without_energy_gain() {
    let mut w = World::new([0.; 3]);
    for (x, v) in [(-1.2, 2.), (0., 0.), (1.2, -2.)] {
        let mut b = Body::sphere([x, 0., 0.], 0.5, 1.);
        b.velocity[0] = v;
        b.restitution = 1.;
        b.friction = 0.;
        w.add(b);
    }
    w.set_restitution_mode(RestitutionMode::Impulse);
    w.step(0.5).unwrap();
    let velocities: Vec<_> = w.bodies().iter().map(|b| b.velocity[0]).collect();
    near(velocities[0], -2.);
    near(velocities[1], 0.);
    near(velocities[2], 2.);
    let energy = w
        .bodies()
        .iter()
        .map(|b| 0.5 * b.mass * b.velocity[0] * b.velocity[0])
        .sum::<f64>();
    near(energy, 4.);
    let stats = w.solver_stats();
    assert!(stats.velocity_converged);
    assert!(stats.position_converged);
}

/// A plate of this mass and 4 x 2 x 10 cm that leans by `lean` degrees and touches
/// the floor at z = 0.
fn leaning_plate(mass: f64, lean: f64) -> Body {
    let size = [0.04, 0.02, 0.1];
    let corners = (0..8).map(|k| {
        std::array::from_fn(|axis| if k >> axis & 1 == 1 { 0.5 } else { -0.5 } * size[axis])
    });
    let faces = [
        [0, 2, 1],
        [1, 2, 3],
        [4, 5, 6],
        [5, 7, 6],
        [0, 1, 4],
        [1, 5, 4],
        [2, 6, 3],
        [3, 6, 7],
        [0, 4, 2],
        [2, 4, 6],
        [1, 3, 5],
        [3, 7, 5],
    ];
    let mesh = Mesh::new(corners.collect(), faces.to_vec()).unwrap();
    let mut plate = Body::moving_mesh(mesh, mass);
    let [a, b, c] = size.map(|s| s * s * mass / 12.);
    plate.mesh_inertia_tensor =
        Some(InertiaTensor::new([b + c, a + c, a + b, 0., 0., 0.]).unwrap());
    let (sin, cos) = lean.to_radians().sin_cos();
    let half = (0.5 * lean).to_radians();
    plate.orientation = [half.cos(), 0., half.sin(), 0.];
    plate.position = [0., 0., 0.02 * sin + 0.05 * cos - 1e-9];
    plate
}

/// A plate of 10 g that leans on the floor like a strut, and a ball of 1 kg that
/// slides over its upper end. Friction nearly holds the strut in place, and the
/// sweeps go around in circles.
fn strut_under_a_ball(direct: bool) -> (World, Vec<ContactEvent>) {
    let plate = leaning_plate(0.01, 28.);
    let (sin, cos) = 28_f64.to_radians().sin_cos();
    let (along, above) = (0.008, 0.05 + 0.03 - 1e-9);
    let at = [
        along * cos + above * sin,
        0.,
        plate.position[2] - along * sin + above * cos,
    ];
    let mut ball = Body::sphere(at, 0.03, 1.);
    ball.velocity = [-1., 1., -2.];

    let mut world = World::new([0., 0., -9.81]);
    world.add(Body::plane([0., 0., 1.], 0.));
    world.add(plate);
    world.add(ball);
    world.set_mesh_plane_corners(true);
    world.set_direct_solve(direct);
    world
        .set_solver_settings(SolverSettings {
            velocity_sweeps: Some(20_000),
            position_sweeps: Some(4_096),
        })
        .unwrap();
    let (_, events) = world
        .step_with(1e-5, &|_: &ContactPoint| PairMaterial {
            friction: Some(0.4),
            restitution: Some(0.),
            ..PairMaterial::default()
        })
        .unwrap();
    (world, events)
}

#[test]
fn a_direct_solve_settles_a_strut_that_sweeps_do_not() {
    let (swept, _) = strut_under_a_ball(false);
    assert!(!swept.direct_solve());
    assert!(swept.solver_stats().velocity_residual > 0.1);

    let (solved, events) = strut_under_a_ball(true);
    assert!(solved.direct_solve());
    assert!(solved.solver_stats().velocity_residual < 1e-5);
    // The last substep ends with the velocities that the step leaves.
    let last = events.iter().map(|e| e.time).fold(0., f64::max);
    let dot = |a: [f64; 3], b: [f64; 3]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let size = |a: [f64; 3]| dot(a, a).sqrt();
    let mut pressed = 0;
    for event in events.iter().filter(|e| e.time == last) {
        let (press, rub) = (event.normal_impulse(), event.friction_impulse());
        let leaving = dot(event.velocity_after, event.point.normal);
        let sliding = event.sliding_after();
        // Nothing closes in, and only what stays together is pressed.
        assert!(press >= 0. && leaving > -1e-4, "{leaving}");
        if press > 1e-6 {
            pressed += 1;
            assert!(leaving < 1e-4, "{leaving}");
            // Friction stays within its limit, and opposes what still slides.
            assert!(size(rub) <= 0.4 * press * (1. + 1e-9));
            if size(sliding) > 1e-3 {
                let against = -dot(rub, sliding) / (size(rub) * size(sliding));
                assert!(against > 1. - 1e-6, "{against}");
                near(size(rub) / press, 0.4);
            }
        }
    }
    assert!(pressed >= 2);
    // What the contacts took is what the bodies lost.
    let taken: f64 = events.iter().map(|e| e.energy_lost).sum();
    assert!(taken > 0. && taken < 3.);
}

/// Light plates on the floor, far apart, and a heavy ball that hits each of them from
/// above. Takes how far each plate leans and how fast its ball slides. Returns the
/// energy that the hits took, and the velocities afterwards.
fn balls_hit_plates(cases: &[(f64, f64)], limit: bool) -> (f64, Vec<[f64; 3]>) {
    let mut world = World::new([0.; 3]);
    world.add(Body::plane([0., 0., 1.], 0.));
    for (number, &(lean, slide)) in cases.iter().enumerate() {
        let away = 10. * number as f64;
        let mut plate = leaning_plate(0.02, lean);
        let (sin, cos) = lean.to_radians().sin_cos();
        let top = plate.position[2] + 0.02 * sin + 0.05 * cos;
        plate.position[0] = away;
        let corner = away + 0.05 * sin - 0.02 * cos;
        let mut ball = Body::sphere([corner, 0., top + 0.03 - 1e-9], 0.03, 1.);
        ball.velocity = [slide, 1., -3.];
        world.add(plate);
        world.add(ball);
    }
    world.set_mesh_plane_corners(true);
    world.set_direct_solve(true);
    world.set_bounce_limit(limit);
    assert_eq!(world.bounce_limit(), limit);
    let settings = SolverSettings {
        velocity_sweeps: Some(20_000),
        position_sweeps: None,
    };
    world.set_solver_settings(settings).unwrap();
    let (_, events) = world
        .step_with(1e-9, &|_: &ContactPoint| PairMaterial {
            friction: Some(0.5),
            restitution: Some(0.8),
            ..PairMaterial::default()
        })
        .unwrap();
    assert!(world.solver_stats().velocity_residual < 1e-9);
    let motions = world.bodies()[1..].iter();
    (
        events.iter().map(|e| e.energy_lost).sum(),
        motions
            .flat_map(|b| [b.velocity, b.angular_velocity])
            .collect(),
    )
}

/// Each contact has its own bounce speed to reach. Together they can ask for more energy
/// than there was.
#[test]
fn a_hit_creates_no_energy_where_the_bounce_is_limited() {
    let (mut creating, mut limited, mut same) = (0, 0, 0);
    for lean in 1..20 {
        for slide in -4..=4 {
            let (lean, slide) = (4. * f64::from(lean), f64::from(slide));
            let (lost, free) = balls_hit_plates(&[(lean, slide)], false);
            let (kept, bound) = balls_hit_plates(&[(lean, slide)], true);
            assert!(kept > -1e-9, "{lean} {slide}: {kept} J");
            if lost < -1e-6 {
                creating += 1;
                // As much bounce as the energy allows.
                limited += usize::from(kept < 0.01);
            } else if lost > 0. {
                same += 1;
                assert_eq!(free, bound, "{lean} {slide}");
            }
        }
    }
    assert!(creating >= 10 && same > 100, "{creating} {same}");
    assert_eq!(limited, creating);
}

#[test]
fn hits_far_apart_are_limited_one_by_one() {
    // The first two create energy without the limit, the last does not.
    let cases = [(44., 4.), (4., -4.), (20., 0.)];
    let (_, together) = balls_hit_plates(&cases, true);
    let alone: Vec<[f64; 3]> = cases
        .iter()
        .flat_map(|&case| balls_hit_plates(&[case], true).1)
        .collect();
    let without = balls_hit_plates(&cases[..1], false).0;
    assert!(without < -0.1 && balls_hit_plates(&cases[1..2], false).0 < -0.1);
    assert!(balls_hit_plates(&cases[2..], false).0 > 0.);
    assert_eq!(together.len(), alone.len());
    for (a, b) in together.iter().flatten().zip(alone.iter().flatten()) {
        assert!((a - b).abs() < 1e-6, "{a} {b}");
    }
}

/// A light ball just above the floor, and a heavy one that overlaps it from
/// above and is leaving. Taking the two apart pushes the light one down.
fn heavy_on_light(recheck: bool, direct: bool) -> World {
    let mut world = World::new([0.; 3]);
    world.add(Body::plane([0., 0., 1.], 0.));
    world.add(Body::sphere([0., 0., 0.01 + 1e-4], 0.01, 1e-4));
    let mut heavy = Body::sphere([0., 0., 0.02 + 0.05 - 9e-4], 0.05, 10.);
    heavy.velocity = [0., 0., 1.];
    world.add(heavy);
    world.set_overlap_recheck(recheck);
    world.set_direct_solve(direct);
    world
        .set_solver_settings(SolverSettings {
            velocity_sweeps: None,
            position_sweeps: Some(1_000),
        })
        .unwrap();
    world.step(1e-6).unwrap();
    world
}

#[test]
fn bodies_are_not_pushed_into_others_unnoticed() {
    let sunk = |world: &World| 0.01 - world.bodies()[1].position[2];
    let overlap = |world: &World| {
        let [light, heavy] = [1, 2].map(|k| world.bodies()[k].position[2]);
        0.06 - (heavy - light)
    };
    // The heavy ball pushed the light one into the floor, which pushed it back
    // into the heavy one. The solver reports that all is well.
    let old = heavy_on_light(false, false);
    assert!(overlap(&old) > 5e-4, "{}", overlap(&old));
    assert!(old.solver_stats().position_converged);
    assert!(old.parted_pairs().is_empty());

    // It now notices, but sweeps hardly lift a ball that is 100000 times heavier.
    let swept = heavy_on_light(true, false);
    assert!(swept.overlap_recheck());
    assert!(!swept.solver_stats().position_converged);
    assert!(sunk(&swept).max(overlap(&swept)) > 5e-4);

    let solved = heavy_on_light(true, true);
    assert!(solved.solver_stats().position_converged);
    assert!(solved.solver_stats().position_sweeps < 200);
    assert!(solved.parted_pairs().contains(&[0, 1]));
    assert!(sunk(&solved).abs() < 1e-11, "{}", sunk(&solved));
    assert!(overlap(&solved) < 1e-11, "{}", overlap(&solved));
}

/// Boxes in a row, in turn light and a million times heavier, between two walls.
/// The first two overlap, and all of the gap that this needs is further along.
#[test]
fn a_row_of_boxes_is_moved_apart_at_once() {
    const HALF: f64 = 0.01;
    let corner = |k: usize| std::array::from_fn(|i| if k & (1 << i) == 0 { -HALF } else { HALF });
    let faces = [
        [0, 2, 3, 1],
        [4, 5, 7, 6],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 4, 6, 2],
        [1, 3, 7, 5],
    ];
    let triangles = faces
        .iter()
        .flat_map(|&[a, b, c, d]| [[a, b, c], [c, d, a]]);
    let cube = Mesh::new((0..8).map(corner).collect(), triangles.collect()).unwrap();
    let mut world = World::new([0.; 3]);
    world.add(Body::plane([1., 0., 0.], 0.));
    let mut end = 0.;
    for (k, gap) in [0., -1e-3, 1e-5, 1e-5, 1e-5, 1e-5].into_iter().enumerate() {
        let mass = if k % 2 == 0 { 1e-5 } else { 10. };
        let mut body = Body::uniform_mesh(cube.clone(), mass).unwrap();
        body.position = [end + gap + HALF, 0., 0.];
        end += gap + 2. * HALF;
        world.add(body);
    }
    world.add(Body::plane([-1., 0., 0.], -(end + 1.1e-3)));
    world.set_overlap_recheck(true);
    world.set_direct_solve(true);
    world
        .set_solver_settings(SolverSettings {
            velocity_sweeps: None,
            position_sweeps: Some(4_096),
        })
        .unwrap();
    world.step(1e-6).unwrap();
    let stats = world.solver_stats();
    assert!(stats.position_converged);
    assert!(stats.position_sweeps < 200, "{}", stats.position_sweeps);
    for pair in world.bodies()[1..7].windows(2) {
        let between = pair[1].position[0] - pair[0].position[0] - 2. * HALF;
        assert!(between > -1e-11, "{between}");
    }
}

#[test]
fn a_step_with_too_many_parts_is_refused() {
    // A ball that bounces between two plates, a thousand times in the step.
    let mut world = World::new([0.; 3]);
    world.add(Body::plane([0., 0., 1.], 0.));
    world.add(Body::plane([0., 0., -1.], -0.022));
    let mut ball = Body::sphere([0., 0., 0.011], 0.01, 1.);
    ball.velocity = [0., 0., 2.];
    ball.restitution = 1.;
    world.add(ball);
    for plate in 0..2 {
        world.body_mut(plate).unwrap().restitution = 1.;
    }
    world.set_most_substeps(100);
    assert!(world.step(1.).is_err());
    assert_eq!(world.bodies()[2].position, [0., 0., 0.011]);
    assert_eq!(world.time(), 0.);
    world.set_most_substeps(65_536);
    assert!(world.step(1.).unwrap().substeps > 1_000);
}

/// A shape in the x-z plane with the given corners, 0.1 deep.
fn prism(outline: &[[f64; 2]], triangles: &[[usize; 3]]) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
    let n = outline.len();
    let corners = [-0.05, 0.05]
        .iter()
        .flat_map(|&y| outline.iter().map(move |&[x, z]| [x, y, z]))
        .collect();
    let mut faces = Vec::new();
    for &[a, b, c] in triangles {
        faces.extend([[a, b, c], [c + n, b + n, a + n]]);
    }
    for a in 0..n {
        let b = (a + 1) % n;
        faces.extend([[b, a, a + n], [b, a + n, b + n]]);
    }
    (corners, faces)
}

/// Two feet, 0.8 apart, with nothing between them or as one bench. They reach 0.1 below
/// the origin.
fn on_two_feet(bench: bool) -> Mesh {
    if bench {
        let outline = [
            [-0.5, -0.1],
            [-0.4, -0.1],
            [-0.4, 0.],
            [0.4, 0.],
            [0.4, -0.1],
            [0.5, -0.1],
            [0.5, 0.1],
            [-0.5, 0.1],
        ];
        let triangles = [
            [0, 1, 2],
            [0, 2, 7],
            [2, 3, 7],
            [3, 6, 7],
            [3, 5, 6],
            [3, 4, 5],
        ];
        let (corners, faces) = prism(&outline, &triangles);
        return Mesh::new(corners, faces).unwrap();
    }
    let (mut corners, mut faces) = (Vec::new(), Vec::new());
    for x in [-0.5, 0.4] {
        let outline = [[x, -0.1], [x + 0.1, -0.1], [x + 0.1, 0.], [x, 0.]];
        let (more, sides) = prism(&outline, &[[0, 1, 2], [0, 2, 3]]);
        let first = corners.len();
        faces.extend(sides.into_iter().map(|face| face.map(|k| k + first)));
        corners.extend(more);
    }
    Mesh::new(corners, faces).unwrap()
}

#[test]
fn a_foot_does_not_sink_in_while_another_one_stands() {
    for bench in [false, true] {
        let mut world = World::new([0., 0., -9.81]);
        let slab = [[-1., -0.2], [1., -0.2], [1., 0.], [-1., 0.]];
        let (corners, faces) = prism(&slab, &[[0, 1, 2], [0, 2, 3]]);
        world.add(Body::mesh(Mesh::new(corners, faces).unwrap()));
        // It tips over the left foot until the right one lands.
        let tilt: f64 = 0.02;
        let mut body = Body::moving_mesh(on_two_feet(bench), 1.);
        body.mesh_inertia = Some(0.1);
        body.restitution = 0.;
        body.orientation = [(0.5 * tilt).cos(), 0., -(0.5 * tilt).sin(), 0.];
        body.position = [0., 0., 0.5 * tilt.sin() + 0.1 * tilt.cos()];
        world.add(body);
        let mut deepest: f64 = 0.;
        for _ in 0..200 {
            world.step(1e-3).unwrap();
            let body = &world.bodies()[1];
            for x in [-0.5, 0.5] {
                deepest = deepest.max(-body.world_point([x, 0., -0.1])[2]);
            }
        }
        assert!(deepest < 1e-4, "bench {bench}: {deepest}");
        let [_, _, y, _] = world.bodies()[1].orientation;
        assert!(
            y.abs() < 1e-4,
            "bench {bench}: it still tilts by {}",
            2. * y
        );
    }
}

#[test]
fn a_shallow_contact_in_a_hollow_does_not_hide_a_deep_one() {
    // The sides of a flat trough rise by 1 in 5. One lower edge of a box just touches the
    // left side, and the other one is 0.5 mm deep in the right side.
    const SLOPE: f64 = 0.2;
    let trough = [[-1., -0.2], [1., -0.2], [1., SLOPE], [0., 0.], [-1., SLOPE]];
    let (corners, faces) = prism(&trough, &[[0, 1, 3], [1, 2, 3], [0, 3, 4]]);
    let longer = corners
        .into_iter()
        .map(|[x, y, z]| [x, 4. * y, z])
        .collect();
    let outline = [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]];
    let (corners, box_faces) = prism(&outline, &[[0, 1, 2], [0, 2, 3]]);
    let mut world = World::new([0.; 3]);
    world.add(Body::mesh(Mesh::new(longer, faces).unwrap()));
    let mut body = Body::moving_mesh(Mesh::new(corners, box_faces).unwrap(), 1.);
    let aside = 5e-4 / (2. * SLOPE);
    body.position = [aside, 0., 0.1 + SLOPE * (0.1 - aside) - 1e-10];
    world.add(body);
    world.step(1e-6).unwrap();
    assert!(world.solver_stats().position_converged);
    for x in [-0.1, 0.1] {
        let [x, _, z] = world.bodies()[1].world_point([x, 0., -0.1]);
        let gap = z - SLOPE * x.abs();
        assert!(gap > -1e-9, "{gap} m at {x}");
    }
}

/// Balls on a floor, each a little above the last one.
fn stacked(masses: &[f64], gap: f64) -> World {
    let mut world = World::new([0., 0., -9.81]);
    world.set_overlap_recheck(true);
    // A heavy ball on a light one takes many sweeps.
    let settings = SolverSettings {
        velocity_sweeps: Some(10_000),
        ..Default::default()
    };
    world.set_solver_settings(settings).unwrap();
    world.add(Body::plane([0., 0., 1.], 0.));
    for (k, &mass) in masses.iter().enumerate() {
        let height = 0.1 + k as f64 * (0.2 + gap);
        world.add(Body::sphere([0., 0., height], 0.1, mass));
    }
    world
}

#[test]
fn a_gap_of_rounding_errors_does_not_hide_a_support() {
    // All balls fall alike, so the gap between them stays during the step. Only the
    // push of the floor tells that the heavy one rests as well.
    let mut world = stacked(&[1., 100.], 3e-13);
    world.step(1e-3).unwrap();
    for body in &world.bodies()[1..] {
        assert!(body.velocity[2].abs() < 1e-9, "{:?}", body.velocity);
    }
    // One that is clearly above goes on falling.
    let mut world = stacked(&[1., 100.], 1e-4);
    world.step(1e-3).unwrap();
    let speed = world.bodies()[2].velocity[2];
    assert!((speed + 9.81e-3).abs() < 1e-12, "{speed}");
}

#[test]
fn a_gap_of_rounding_errors_does_not_cut_a_step_short() {
    let steps = |gap: f64| {
        let mut world = stacked(&[1.], 0.);
        world.body_mut(1).unwrap().position[2] += gap;
        world.step(1e-3).unwrap().substeps
    };
    assert_eq!(steps(5e-10), 1);
    // From here it lands on the way.
    assert!(steps(1e-6) > 1);
}

#[test]
fn pairs_that_move_apart_by_themselves_are_reported_when_they_are_parted() {
    for (recheck, speed) in [(true, 1.), (true, -1.), (false, 1.)] {
        let mut world = World::new([0.; 3]);
        world.set_overlap_recheck(recheck);
        for side in [-1., 1.] {
            let mut ball = Body::sphere([0.0099 * side, 0., 0.], 0.01, 1.);
            ball.velocity = [speed * side, 0., 0.];
            world.add(ball);
        }
        world.step(1e-6).unwrap();
        let apart = world.bodies()[1].position[0] - world.bodies()[0].position[0];
        assert!(apart > 0.02 - 1e-9, "{apart}");
        // Those that run into each other push, which a contact event tells.
        let silent = recheck && speed > 0.;
        assert_eq!(
            world.parted_pairs(),
            if silent { &[[0, 1]][..] } else { &[] },
            "recheck {recheck}, speed {speed}"
        );
    }
}

#[test]
fn a_hinged_body_is_turned_out_of_another_one_at_once() {
    // A steep bar on a hinge just above the floor. Its lower corner is 0.1 mm inside,
    // close to the hinge, so only a turn of the long bar can lift it.
    const HALF: f64 = 0.05;
    let outline = [[-HALF, -0.5], [HALF, -0.5], [HALF, 0.5], [-HALF, 0.5]];
    let (corners, faces) = prism(&outline, &[[0, 1, 2], [0, 2, 3]]);
    let bar = Mesh::new(corners, faces).unwrap();
    let corner = |body: &Body| body.world_point([-HALF, 0., -0.5])[2];
    let hinge = [0., 0., -0.5 + HALF];
    let moved = |direct: bool| {
        let mut world = World::new([0.; 3]);
        world.add(Body::plane([0., 0., 1.], 0.));
        let mut body = Body::uniform_mesh(bar.clone(), 1.).unwrap();
        let tilt: f64 = 0.1;
        body.orientation = [(0.5 * tilt).cos(), 0., -(0.5 * tilt).sin(), 0.];
        body.position = [0.; 3];
        body.position[2] = -1e-4 - corner(&body);
        body.friction = 0.;
        let middle = body.world_point(hinge);
        let bar = world.add(body);
        world.add_hinge(0, bar, middle, [0., 1., 0.], 0.1).unwrap();
        world.set_direct_solve(direct);
        world.step(1e-6)?;
        let body = &world.bodies()[bar];
        let gap: f64 = (0..3)
            .map(|k| (body.world_point(hinge)[k] - middle[k]).abs())
            .sum();
        assert!(gap < 1e-9, "{gap}");
        Ok::<_, String>((corner(body), world.solver_stats()))
    };
    // Lifting it and pulling it back to the hinge in turn gets nowhere.
    assert!(moved(false).is_err());
    let (height, stats) = moved(true).unwrap();
    assert!((-1e-11..1e-6).contains(&height), "{height}");
    assert!(stats.position_converged);
    assert!(stats.position_sweeps < 10, "{}", stats.position_sweeps);
}

#[test]
fn a_hinged_body_does_not_end_up_in_a_third_one() {
    // A bar on a hinge lies 1 mm deep in a fixed ball under its far end. The ball above
    // that end is free, and only 0.2 mm away.
    const RADIUS: f64 = 0.02;
    let half = [0.5, 0.02, 0.02];
    let outline = [
        [-half[0], -half[2]],
        [half[0], -half[2]],
        [half[0], half[2]],
        [-half[0], half[2]],
    ];
    let (corners, faces) = prism(&outline, &[[0, 1, 2], [0, 2, 3]]);
    let bar = Mesh::new(corners, faces).unwrap();
    let depths = |recheck: bool| {
        let mut world = World::new([0.; 3]);
        let bar = world.add(Body::uniform_mesh(bar.clone(), 1.).unwrap());
        let far = 0.45;
        let low = world.add(Body::sphere(
            [far, 0., -half[2] - RADIUS + 1e-3],
            RADIUS,
            0.,
        ));
        let high = world.add(Body::sphere(
            [far, 0., half[2] + RADIUS + 2e-4],
            RADIUS,
            0.1,
        ));
        let hinge = [-half[0], 0., 0.];
        let post = world.add(Body::sphere([-1., 0., 0.], RADIUS, 0.));
        world
            .add_hinge(post, bar, hinge, [0., 1., 0.], 0.02)
            .unwrap();
        world.set_direct_solve(true);
        world.set_overlap_recheck(recheck);
        world.step(1e-6).unwrap();
        // The balls touch the flat sides of the bar.
        [low, high].map(|ball| {
            let bodies = world.bodies();
            let [w, x, y, z] = bodies[bar].orientation;
            let up = [
                2. * (x * z + w * y),
                2. * (y * z - w * x),
                1. - 2. * (x * x + y * y),
            ];
            let away: f64 = (0..3)
                .map(|k| (bodies[ball].position[k] - bodies[bar].position[k]) * up[k])
                .sum();
            half[2] + RADIUS - away.abs()
        })
    };
    // Moved out of one ball, it ends up in the other.
    let [low, high] = depths(false);
    assert!(low.max(high) > 1e-4, "{low}, {high}");
    let [low, high] = depths(true);
    assert!(low < 1e-9 && high < 1e-9, "{low}, {high}");
}
