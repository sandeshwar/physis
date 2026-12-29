use physis_sim::marine::{Fish, Habitat, School, Species};

fn water(_: [f64; 3]) -> Habitat {
    Habitat {
        bed: -20.,
        surface: 20.,
        current: [0.; 3],
    }
}

fn passive() -> Species {
    Species {
        cruise_speed: 0.,
        ..Species::default()
    }
}

#[test]
fn drag_matches_quadratic_decay_relative_to_moving_water() {
    // Initial relative velocity (3,4,0), Cd=0.2, L=0.3 m, k=0.5 /m.
    let f = Fish {
        position: [5., 5., -2.],
        velocity: [4., 4., 0.],
    };
    let mut school = School::with_species([50.; 2], vec![f], passive()).unwrap();
    let stats = school
        .step(2., |p| Habitat {
            current: [1., 0., 0.],
            ..water(p)
        })
        .unwrap();
    assert_eq!(stats.neighbor_checks, 0);
    let result = school.fish()[0];
    for (a, b) in result.velocity.into_iter().zip([1.5, 4. / 6., 0.]) {
        assert!((a - b).abs() < 1e-12, "{a} {b}");
    }
    let distance = 6_f64.ln() / 0.5;
    assert!((result.position[0] - 7. - 0.6 * distance).abs() < 0.001);
    assert!((result.position[1] - 5. - 0.8 * distance).abs() < 0.001);
}

#[test]
fn archimedes_force_and_terminal_speed_match_closed_forms() {
    for density in [1000., 1050.] {
        let acceleration = 9.80665 * (1025. / density - 1.);
        let mut species = Species {
            density,
            drag_coefficient: 0.,
            ..passive()
        };
        let f = Fish {
            position: [4., 4., 0.],
            velocity: [0.; 3],
        };
        let mut school = School::with_species([10.; 2], vec![f], species).unwrap();
        school.step(2., water).unwrap();
        assert!((school.fish()[0].position[2] - 2. * acceleration).abs() < 1e-12);
        assert!((school.fish()[0].velocity[2] - 2. * acceleration).abs() < 1e-12);
        species.drag_coefficient = 0.2;
        let terminal =
            acceleration.signum() * (acceleration.abs() / (0.5 * 1025. / density)).sqrt();
        let mut school = School::with_species([10.; 2], vec![f], species).unwrap();
        school.step(18., water).unwrap();
        assert!((school.fish()[0].velocity[2] - terminal).abs() < 1e-5);
    }
}

#[test]
fn swimmer_maintains_cruise_and_nearby_fish_separate() {
    let f = Fish {
        position: [4., 4., 0.],
        velocity: [0.75, 0., 0.],
    };
    let mut school = School::new([20.; 2], vec![f]).unwrap();
    school.step(4., water).unwrap();
    assert!((school.fish()[0].position[0] - 7.).abs() < 1e-12);
    let mut school = School::new(
        [20.; 2],
        vec![
            f,
            Fish {
                position: [4., 4.12, 0.],
                ..f
            },
        ],
    )
    .unwrap();
    school.step(0.5, water).unwrap();
    let pair = school.fish();
    assert!(pair[1].position[1] - pair[0].position[1] > 0.3);
    assert!((pair[0].position[1] + pair[1].position[1] - 8.12).abs() < 1e-12);
}

#[test]
fn school_avoids_coast_and_tracks_moving_water_for_twenty_seconds() {
    let mut school = School::new(
        [18., 12.],
        (0..36)
            .map(|i| Fish {
                position: [6. + (i % 6) as f64 * 0.38, 4. + (i / 6) as f64 * 0.38, -0.6],
                velocity: [0.8, 0.1, -0.05],
            })
            .collect(),
    )
    .unwrap();
    for step in 0..400 {
        let time = step as f64 * 0.05;
        let sample = |[x, y, z]: [f64; 3]| Habitat {
            surface: 0.12 * (0.8 * time).sin(),
            bed: (0.6 * (x - 14.)).max(-3.),
            current: [
                0.16 * (y * 0.35 + time).cos(),
                0.09 * z,
                0.04 * (time + 0.2 * x).sin(),
            ],
        };
        school.step(0.05, sample).unwrap();
        for f in school.fish() {
            let h = sample(f.position);
            let [x, y, z] = f.position;
            assert!((0.0..=18.).contains(&x) && (0.0..=12.).contains(&y));
            assert!(z >= h.bed + 0.03 && z <= h.surface - 0.03);
            assert!(f.velocity.iter().all(|v| v.abs() < 1.5));
        }
    }
    assert!((school.time() - 20.).abs() < 1e-10);
}

#[test]
fn dry_shore_blocks_drift_and_invalid_updates_roll_back() {
    let mut school = School::with_species(
        [5.; 2],
        vec![Fish {
            position: [1.8, 1., 0.],
            velocity: [1., 0., 0.],
        }],
        passive(),
    )
    .unwrap();
    let terrain = |p: [f64; 3]| Habitat {
        bed: if p[0] >= 2. { 21. } else { -5. },
        ..water(p)
    };
    let report = school.step(1., terrain).unwrap();
    assert!(report.boundary_corrections > 0);
    let before = school.fish()[0];
    assert!(before.position[0] < 2.);
    assert_eq!(before.velocity[0], 0.);
    assert!(
        school
            .step(1., |p| Habitat {
                surface: -30.,
                ..water(p)
            })
            .is_err()
    );
    assert!(
        school
            .step(1., |p| Habitat {
                current: [f64::NAN; 3],
                ..water(p)
            })
            .is_err()
    );
    assert!(school.step(-1., water).is_err());
    assert_eq!(before, school.fish()[0]);
    assert_eq!(school.time(), 1.);
    assert!(School::new([5., 5.], vec![]).is_err());
    assert!(
        School::with_species(
            [5., 5.],
            vec![before],
            Species {
                density: 0.,
                ..passive()
            }
        )
        .is_err()
    );
}

#[test]
fn sparse_school_does_not_scan_all_pairs() {
    let mut school = School::new(
        [5000., 5.],
        (0..1000)
            .map(|i| Fish {
                position: [4. * i as f64 + 1., 2., 0.],
                velocity: [0.75, 0., 0.],
            })
            .collect(),
    )
    .unwrap();
    let stats = school.step(0.05, water).unwrap();
    assert_eq!(stats.neighbor_checks, 0);
}

#[test]
fn boundary_corrections_use_the_actual_column_and_current() {
    let f = Fish {
        position: [0., 1., 2.],
        velocity: [0.; 3],
    };
    let mut s = School::with_species([5.; 2], vec![f], passive()).unwrap();
    // The entered wall coordinate is over water, but the legal centre
    // position is on land. The fish must never be teleported to dry ground.
    assert!(
        s.step(0.05, |p| Habitat {
            bed: if p[0] > 0.02 { 1. } else { -2. },
            surface: 0.,
            ..water(p)
        })
        .is_err()
    );
    assert_eq!(s.fish(), &[f]);
    // Snap the fish under a changed surface before evaluating vertical shear.
    let report = s
        .step(0.5, |p| Habitat {
            surface: 0.,
            current: [p[2].max(0.), 0., 0.],
            ..water(p)
        })
        .unwrap();
    assert_eq!(s.fish()[0].velocity, [0.; 3]);
    assert_eq!(s.fish()[0].position, [0.03, 1., -0.03]);
    assert_eq!(report.substeps, 10);
}

#[test]
fn reversing_the_coastal_wind_changes_the_school_drift() {
    let east = |wind| {
        let mut center = 0.;
        physis_sim::coast::Run {
            wind,
            seconds: 1,
            peak_acceleration: 0.,
        }
        .simulate(|snapshot| {
            center = 0.;
            for f in snapshot.fish {
                let [x, y, z] = f.position;
                let bed = snapshot.terrain.elevation(x, y).unwrap();
                // Stay submerged throughout the +/- 12 cm wave.
                assert!(z > bed && z < -0.12);
                center += x / snapshot.fish.len() as f64;
            }
            Ok(())
        })
        .unwrap();
        center
    };
    let following = east(10.);
    let opposing = east(-10.);
    assert!(following > opposing + 0.05, "{following} vs {opposing}");
}
