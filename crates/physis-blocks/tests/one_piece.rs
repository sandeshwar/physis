//! One piece against textbook formulas, and the energy record.

use physis_blocks::{
    Air, BlockError, Floor, Library, Origin, PairProperty, Piece, Scene, Shape, State,
    Surroundings, Tolerances, Treatment,
};
use physis_materials::MaterialError;

const STEEL: &str = "structural_steel";
const OAK: &str = "oak_along_grain";
const ROOM: f64 = 293.15;
const G: f64 = 9.806_65;

fn on_floor(floor: &str) -> Surroundings {
    Surroundings {
        floor: Some(Floor::level(floor, 0.0)),
        ..Surroundings::earth()
    }
}

/// A steel floor that slopes down towards +x.
fn slope(degrees: f64) -> Surroundings {
    let (sin, cos) = degrees.to_radians().sin_cos();
    Surroundings {
        floor: Some(Floor {
            material: STEEL.to_string(),
            normal: [sin, 0.0, cos],
            offset: 0.0,
        }),
        ..Surroundings::earth()
    }
}

/// Turn about y, which lays a box flat on [`slope`].
fn tilt(degrees: f64) -> [f64; 4] {
    let (sin, cos) = (0.5 * degrees.to_radians()).sin_cos();
    [cos, 0.0, sin, 0.0]
}

fn scene(shape: Shape, material: &str, start: State, around: Surroundings) -> Scene {
    let library = Library::builtin().unwrap();
    let piece = Piece::new(shape, material, &library).unwrap();
    Scene::new(piece, start, around, library).unwrap()
}

fn cube(edge: f64) -> Shape {
    Shape::Box { size: [edge; 3] }
}

fn missing(result: Result<(), BlockError>) -> (String, String) {
    match result {
        Err(BlockError::Material(MaterialError::MissingProperty { material, property })) => {
            (material, property)
        }
        other => panic!("expected a missing value, got {other:?}"),
    }
}

#[track_caller]
fn assert_close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance,
        "{got} is not within {tolerance} of {expected}"
    );
}

#[test]
fn a_fall_matches_the_formula_for_every_shape() {
    let rod = Shape::Cylinder {
        radius: 0.02,
        height: 0.3,
    };
    // The spin pulls on the rod, so its load is compared with its strength.
    for (shape, values) in [
        (Shape::Sphere { radius: 0.05 }, 1),
        (cube(0.1), 1),
        (rod, 2),
    ] {
        let mut start = State::at([1.0, 2.0, 50.0], ROOM);
        start.velocity = [3.0, 0.0, 4.0];
        start.spin = [1.0, 2.0, 3.0];
        let mut fall = scene(shape, STEEL, start, on_floor(STEEL));
        fall.advance(1.5).unwrap();
        let state = fall.state();
        assert_close(state.position[0], 1.0 + 3.0 * 1.5, 1e-9);
        assert_close(
            state.position[2],
            50.0 + 4.0 * 1.5 - 0.5 * G * 1.5 * 1.5,
            1e-9,
        );
        assert_close(state.velocity[2], 4.0 - G * 1.5, 1e-9);
        let energy = fall.energy();
        assert_close(energy.unexplained_motion(), 0.0, 1e-9 * energy.start);
        assert!(fall.hits().is_empty());
        // Falling needs no friction or bounce.
        assert_eq!(fall.report().values.len(), values);
    }
}

#[test]
fn bounces_follow_the_restitution_and_stop() {
    let radius = 0.05;
    let start = State::at([0.0, 0.0, 1.0 + radius], ROOM);
    let mut ball = scene(Shape::Sphere { radius }, STEEL, start, on_floor(STEEL));
    let error = ball.advance(5.0).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("structural_steel + structural_steel")
    );
    ball.assume(PairProperty::Restitution, 0.7).unwrap();
    ball.advance(5.0).unwrap();

    let mass = ball.object(0).mass();
    let mut speed = (2.0 * G).sqrt();
    let mut time = speed / G;
    for (index, hit) in ball.hits().iter().enumerate() {
        // Three hits are fast enough for the published value.
        let restitution = if index < 3 { 0.62 } else { 0.7 };
        assert_eq!(hit.restitution, restitution);
        assert_close(hit.speed, speed, 1e-6);
        assert_close(hit.time, time, 1.1e-3);
        let lost = 0.5 * mass * speed * speed * (1.0 - restitution * restitution);
        assert_close(hit.energy_lost, lost, 1e-6);
        speed *= restitution;
        time += 2.0 * speed / G;
    }
    assert!(ball.hits().len() > 6);
    assert!(speed * speed / (2.0 * G) <= 1e-3);

    assert!(ball.is_at_rest());
    assert_close(ball.state().position[2], radius, 1e-9);
    let energy = ball.energy();
    assert_close(energy.unexplained_motion(), 0.0, 1e-6);
    let all_hits: f64 = ball.hits().iter().map(|hit| hit.energy_lost).sum();
    assert_close(all_hits, energy.lost_in_hits, 1e-9);
    assert_close(
        energy.lost_in_hits + energy.lost_in_contact,
        mass * G * 1.0,
        1e-6,
    );
}

#[test]
fn a_sliding_block_stops_where_kinetic_friction_says() {
    let mut start = State::at([0.0, 0.0, 0.05], ROOM);
    start.velocity = [2.0, 0.0, 0.0];
    let mut block = scene(cube(0.1), STEEL, start, on_floor(STEEL));
    block.advance(2.0).unwrap();
    assert!(block.is_at_rest());
    let distance = 2.0 * 2.0 / (2.0 * 0.52 * G);
    assert_close(block.state().position[0], distance, 0.01 * distance);
    let energy = block.energy();
    let motion = 0.5 * block.object(0).mass() * 4.0;
    assert_close(energy.lost_in_contact, motion, 0.01 * motion);
    assert_close(energy.unexplained_motion(), 0.0, 0.01 * motion);
}

#[test]
fn a_block_grips_a_gentle_slope_and_slides_down_a_steep_one() {
    // Static friction of 0.65 holds up to 33 degrees.
    let run = |degrees: f64| {
        let (sin, cos) = f64::to_radians(degrees).sin_cos();
        let mut start = State::at([0.05 * sin, 0.0, 0.05 * cos], ROOM);
        start.orientation = tilt(degrees);
        let mut block = scene(cube(0.1), STEEL, start, slope(degrees));
        block.advance(0.5).unwrap();
        let moved: f64 = (0..3)
            .map(|i| (block.state().position[i] - start.position[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        (block.is_at_rest(), moved)
    };
    let (rests, moved) = run(30.0);
    assert!(rests && moved < 1e-4, "{moved}");

    let (rests, moved) = run(40.0);
    let (sin, cos) = 40.0_f64.to_radians().sin_cos();
    let expected = 0.5 * G * (sin - 0.52 * cos) * 0.25;
    assert!(!rests);
    assert_close(moved, expected, 0.02 * expected);
}

#[test]
fn a_ball_rolls_down_a_slope_at_five_sevenths() {
    let radius = 0.05;
    let (sin, cos) = 10.0_f64.to_radians().sin_cos();
    let start = State::at([radius * sin, 0.0, radius * cos], ROOM);
    let mut ball = scene(Shape::Sphere { radius }, STEEL, start, slope(10.0));
    ball.advance(1.0).unwrap();
    let speed = 5.0 / 7.0 * G * sin;
    let state = ball.state();
    let along = state.velocity[0] * cos - state.velocity[2] * sin;
    assert_close(along, speed, 1e-3 * speed);
    assert_close(state.spin[1] * radius, speed, 1e-3 * speed);
}

/// The hard case: corners, edges and faces hit in turn.
#[test]
fn a_tumbling_block_comes_to_rest_on_a_face_with_its_energy_accounted_for() {
    for orientation in [
        [0.9, 0.3, 0.2, 0.1],
        [0.5, 0.5, 0.6, 0.2],
        [0.2, 0.1, 0.9, 0.7],
    ] {
        let length = orientation.iter().map(|q| q * q).sum::<f64>().sqrt();
        let mut start = State::at([0.0, 0.0, 1.0], ROOM);
        start.orientation = orientation.map(|q| q / length);
        start.spin = [2.0, -1.0, 3.0];
        let size = [0.1, 0.06, 0.04];
        let mut block = scene(Shape::Box { size }, STEEL, start, on_floor(STEEL));
        block.assume(PairProperty::Restitution, 0.7).unwrap();
        block.advance(10.0).unwrap();
        assert!(block.is_at_rest());
        let height = block.state().position[2];
        assert!(
            size.iter().any(|edge| (height - 0.5 * edge).abs() < 2e-4),
            "came to rest at {height}"
        );
        let energy = block.energy();
        let unexplained = energy.unexplained_motion() / energy.start;
        assert!(unexplained.abs() < 1e-9, "{unexplained}");
        // Friction and bounce can only take energy away.
        assert!(
            block
                .hits()
                .iter()
                .all(|hit| hit.energy_lost > -1e-3 * energy.start)
        );
    }
}

#[test]
fn missing_values_are_named_and_can_be_assumed() {
    let start = State::at([0.0, 0.0, 0.5], ROOM);
    let mut block = scene(cube(0.1), OAK, start, on_floor(STEEL));
    let (pair, property) = missing(block.advance(1.0));
    assert_eq!(pair, "oak_along_grain + structural_steel");
    assert_eq!(property, "restitution");
    // Time stopped just before the block landed.
    let landing = (2.0_f64 * 0.45 / G).sqrt();
    assert!(block.time() <= landing && block.time() > landing - 2e-3);

    block.assume(PairProperty::Restitution, 0.4).unwrap();
    // It lands flat, so the missing sliding friction does not matter.
    block.advance(3.0).unwrap();
    assert!(block.is_at_rest());
    let report = block.report();
    let assumed: Vec<_> = report
        .values
        .iter()
        .filter(|value| value.origin == Origin::Assumed)
        .collect();
    assert_eq!(assumed.len(), 1);
    assert_eq!(
        (assumed[0].name.as_str(), assumed[0].value),
        ("restitution", 0.4)
    );
    assert!(report.to_string().contains("restitution: 0.4 (ASSUMED)"));
    assert!(!report.to_string().contains("friction:"));

    // Pushed sideways, it does need it.
    let mut start = State::at([0.0, 0.0, 0.05], ROOM);
    start.velocity = [1.0, 0.0, 0.0];
    let mut pushed = scene(cube(0.1), OAK, start, on_floor(STEEL));
    assert_eq!(missing(pushed.advance(1.0)).1, "kinetic_friction");
    pushed.assume(PairProperty::KineticFriction, 0.9).unwrap();
    pushed.assume(PairProperty::Restitution, 0.4).unwrap();
    // A second value for the same property replaces the first.
    pushed.assume(PairProperty::KineticFriction, 0.3).unwrap();
    pushed.advance(1.0).unwrap();
    let distance = 1.0 / (2.0 * 0.3 * G);
    assert_close(pushed.state().position[0], distance, 0.01 * distance);

    // Thrown, it needs both, so the second must not replace the first.
    start.position[2] = 0.3;
    let mut thrown = scene(cube(0.1), OAK, start, on_floor(STEEL));
    thrown.assume(PairProperty::Restitution, 0.4).unwrap();
    thrown.assume(PairProperty::KineticFriction, 0.3).unwrap();
    thrown.advance(3.0).unwrap();
    assert!(thrown.is_at_rest() && !thrown.hits().is_empty());
}

/// A ball at rest on a slope needs a grip of 2/7 of its steepness to roll, so
/// static friction of 0.65 gives way above 66 degrees.
#[test]
fn a_grip_that_gives_way_uses_sliding_friction_at_once() {
    for (degrees, expected) in [(60.0, "static_friction"), (70.0, "kinetic_friction")] {
        let (sin, cos) = f64::to_radians(degrees).sin_cos();
        let radius = 0.05;
        let start = State::at([radius * sin, 0.0, radius * cos], ROOM);
        let mut ball = scene(Shape::Sphere { radius }, STEEL, start, slope(degrees));
        ball.advance(1e-4).unwrap();
        let values = ball.report().values;
        let friction: Vec<&str> = values
            .iter()
            .map(|value| value.name.as_str())
            .filter(|name| name.contains("friction"))
            .collect();
        assert_eq!(friction, [expected]);
    }
}

fn in_air(shape: Shape, material: &str, start_k: f64, heat_transfer: f64) -> Scene {
    let around = Surroundings {
        gravity: [0.0; 3],
        floor: None,
        air: Some(Air {
            temperature_k: ROOM,
            heat_transfer,
        }),
    };
    scene(shape, material, State::at([0.0; 3], start_k), around)
}

#[test]
fn a_steel_ball_cools_as_the_formula_says() {
    let radius = 0.05;
    let mut ball = in_air(Shape::Sphere { radius }, STEEL, 373.15, 10.0);
    for _ in 0..6 {
        ball.advance(600.0).unwrap();
    }
    let rate = 3.0 * 10.0 / (7850.0 * 490.0 * radius);
    let expected = ROOM + 80.0 * f64::exp(-rate * 3600.0);
    assert_close(ball.state().temperature_k, expected, 1e-9);
    assert_eq!(
        ball.temperature_at([0.0; 3]),
        Some(ball.state().temperature_k)
    );
    assert_eq!(ball.temperature_at([0.0, 0.0, 0.06]), None);
    let energy = ball.energy();
    let heat = ball.object(0).mass() * 490.0 * (373.15 - expected);
    assert_close(energy.heat_to_air, heat, 1e-6 * heat);
}

#[test]
fn an_oak_cylinder_stays_warmer_inside() {
    let shape = Shape::Cylinder {
        radius: 0.05,
        height: 0.3,
    };
    let mut log = in_air(shape, OAK, 373.15, 10.0);
    log.advance(3600.0).unwrap();
    let middle = log.temperature_at([0.0; 3]).unwrap();
    let side = log.temperature_at([0.05, 0.0, 0.0]).unwrap();
    let rim = log.temperature_at([0.05, 0.0, 0.15]).unwrap();
    let mean = log.state().temperature_k;
    assert!(middle > mean && mean > side && side > rim && rim > ROOM);
    assert!(middle - side > 10.0);
    let energy = log.energy();
    assert_close(energy.unexplained_heat(), 0.0, 1e-3 * energy.heat_to_air);
    assert!(
        log.report()
            .to_string()
            .contains("temperature inside resolved")
    );
}

#[test]
fn effects_are_left_out_only_when_they_are_small() {
    let treatment = |scene: &Scene, name: &str| {
        scene
            .report()
            .effects
            .into_iter()
            .find(|effect| effect.name == name)
            .unwrap()
            .treatment
    };
    let mut around = on_floor(STEEL);
    around.air = Some(Air {
        temperature_k: ROOM,
        heat_transfer: 10.0,
    });
    let start = State::at([0.0, 0.0, 1.0], ROOM);
    let ball = |radius, material| {
        let mut ball = scene(Shape::Sphere { radius }, material, start, around.clone());
        ball.advance(0.4).unwrap();
        ball
    };
    let heavy = ball(0.05, STEEL);
    let lift = "lift and buoyancy of the air";
    assert!(matches!(
        treatment(&heavy, lift),
        Treatment::Negligible { .. }
    ));
    let light = ball(0.005, "hdpe");
    assert!(matches!(
        treatment(&light, lift),
        Treatment::NotAvailable(_)
    ));
    assert!(matches!(
        treatment(&light, "drag of the air"),
        Treatment::Computed(_)
    ));
    assert!(matches!(
        treatment(&heavy, "heat exchange with the air"),
        Treatment::Negligible { .. }
    ));
}

#[test]
fn impossible_input_is_refused() {
    let library = Library::builtin().unwrap();
    let piece = Piece::new(cube(0.1), STEEL, &library).unwrap();
    let good = State::at([0.0, 0.0, 1.0], ROOM);
    let build = |start: State, around: Surroundings| {
        Scene::new(piece.clone(), start, around, library.clone())
    };
    assert!(build(good, on_floor(STEEL)).is_ok());
    let inside = build(State::at([0.0; 3], ROOM), on_floor(STEEL)).unwrap_err();
    assert!(inside.to_string().contains("inside the floor"));
    let unknown = build(good, on_floor("cheese")).unwrap_err();
    assert!(unknown.to_string().contains("cheese"));
    for bad in [
        State {
            position: [f64::NAN, 0.0, 1.0],
            ..good
        },
        State {
            orientation: [2.0, 0.0, 0.0, 0.0],
            ..good
        },
        State {
            temperature_k: -1.0,
            ..good
        },
        // Hotter than the steel record allows.
        State {
            temperature_k: 5000.0,
            ..good
        },
    ] {
        assert!(build(bad, on_floor(STEEL)).is_err(), "{bad:?}");
    }
    let mut bad_floor = on_floor(STEEL);
    bad_floor.floor.as_mut().unwrap().normal = [0.0, 0.0, 2.0];
    assert!(build(good, bad_floor).is_err());
    let zero = Tolerances {
        rebound_height: 0.0,
        ..Tolerances::default()
    };
    assert!(
        Scene::with_tolerances(piece.clone(), good, on_floor(STEEL), library.clone(), zero)
            .is_err()
    );

    let mut ready = build(good, on_floor(STEEL)).unwrap();
    assert!(ready.advance(0.0).is_err() && ready.advance(f64::NAN).is_err());
    assert!(ready.assume(PairProperty::Restitution, 1.1).is_err());
    assert!(ready.assume(PairProperty::StaticFriction, -0.1).is_err());
    let mut floating = build(good, Surroundings::earth()).unwrap();
    assert!(floating.assume(PairProperty::Restitution, 0.5).is_err());
}

/// Random boxes and cylinders of 1 to 30 cm, thrown spinning at the floor.
#[test]
fn random_throws_finish_with_the_energy_accounted_for() {
    let library = Library::builtin().unwrap();
    let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
    let mut random = |low: f64, high: f64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        low + (high - low) * (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    for run in 0..40 {
        let shape = if run % 2 == 0 {
            Shape::Box {
                size: std::array::from_fn(|_| random(0.01, 0.3)),
            }
        } else {
            Shape::Cylinder {
                radius: random(0.005, 0.15),
                height: random(0.01, 0.3),
            }
        };
        let mut start = State::at([0.0, 0.0, shape.reach() + random(0.0, 1.0)], ROOM);
        let turn: [f64; 4] = std::array::from_fn(|_| random(-1.0, 1.0));
        let length = turn.iter().map(|q| q * q).sum::<f64>().sqrt();
        start.orientation = turn.map(|q| q / length);
        start.velocity = std::array::from_fn(|_| random(-1.0, 1.0));
        start.spin = std::array::from_fn(|_| random(-5.0, 5.0));
        let piece = Piece::new(shape, STEEL, &library).unwrap();
        let mut thrown = Scene::new(piece, start, on_floor(STEEL), library.clone()).unwrap();
        thrown.assume(PairProperty::Restitution, 0.7).unwrap();
        thrown.advance(4.0).unwrap();
        let energy = thrown.energy();
        let unexplained = energy.unexplained_motion() / energy.start;
        assert!(unexplained.abs() < 1e-3, "{shape:?}: {unexplained}");
        // A cylinder may still be rolling.
        assert!(run % 2 == 1 || thrown.is_at_rest(), "{shape:?}");
        assert!(thrown.state().position[2] > 0.0);
    }
}
