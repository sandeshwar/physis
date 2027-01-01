//! Air that slows down what moves through it.

use physis_blocks::{
    Air, Effect, Floor, Glue, Hinge, Joint, Library, Object, PairProperty, Piece, Scene, Shape,
    Side, Spot, State, Surroundings, Treatment,
};

const ROOM: f64 = 293.15;
const GRAVITY: f64 = 9.806_65;

fn windless(floor: Option<Floor>) -> Surroundings {
    Surroundings {
        floor,
        air: Some(Air {
            temperature_k: ROOM,
            heat_transfer: 10.0,
        }),
        ..Surroundings::earth()
    }
}

fn piece(shape: Shape, material: &str) -> Piece {
    Piece::new(shape, material, &Library::builtin().unwrap()).unwrap()
}

fn high_up(object: impl Into<Object>, height: f64) -> Scene {
    let library = Library::builtin().unwrap();
    let start = State::at([0.0, 0.0, height], ROOM);
    Scene::new(object, start, windless(None), library).unwrap()
}

fn effect(scene: &Scene, name: &str) -> Option<Treatment> {
    let effects = scene.report().effects.into_iter();
    let mut named = effects.filter(|effect: &Effect| effect.name == name);
    named.next().map(|effect| effect.treatment)
}

/// A plastic ball of 1 cm. At its terminal speed of about 15 m/s the standard
/// drag curve has a coefficient of 0.40 (Reynolds number 10 000).
#[test]
fn a_light_ball_reaches_its_terminal_speed() {
    let radius = 0.005;
    let mut ball = high_up(piece(Shape::Sphere { radius }, "hdpe"), 0.0);
    ball.advance(8.0).unwrap();
    let speed = -ball.state().velocity[2];
    ball.advance(1.0).unwrap();
    assert!((ball.state().velocity[2] + speed).abs() < 1e-3 * speed);

    let weight = ball.object(0).mass() * GRAVITY;
    let shadow = std::f64::consts::PI * radius * radius;
    let coefficient = weight / (0.5 * 1.204 * speed * speed * shadow);
    assert!((coefficient / 0.405 - 1.0).abs() < 0.1, "{coefficient}");

    // The air took what the fall gave and the ball no longer has.
    let energy = ball.energy();
    assert!(energy.lost_to_air > 5.0 * energy.kinetic);
    let missing = energy.unexplained_motion().abs();
    assert!(missing < 1e-9 * energy.lost_to_air, "{missing}");
    let values = ball.report().values;
    assert!(values.iter().any(|value| value.name == "viscosity"));
}

/// With a drag that grows with the square of the speed, a fall from rest follows
/// `v = V tanh(g t / V)`. The coefficient of a cube hardly changes at these speeds.
#[test]
fn a_falling_cube_follows_the_formula() {
    let cube = || piece(Shape::Box { size: [0.02; 3] }, "pmma");
    let terminal = {
        let mut cube = high_up(cube(), 0.0);
        cube.advance(15.0).unwrap();
        -cube.state().velocity[2]
    };
    let mut cube = high_up(cube(), 0.0);
    for _ in 0..4 {
        cube.advance(0.5).unwrap();
        let speed = -cube.state().velocity[2];
        let expected = terminal * (GRAVITY * cube.time() / terminal).tanh();
        assert!((speed / expected - 1.0).abs() < 0.01, "{speed} {expected}");
    }
}

/// Steel weighs more for its size, so the air matters less to it.
#[test]
fn a_heavy_ball_lands_before_a_light_one() {
    let fallen = |material| {
        let mut ball = high_up(piece(Shape::Sphere { radius: 0.01 }, material), 0.0);
        ball.advance(2.0).unwrap();
        -ball.state().position[2]
    };
    let empty = 0.5 * GRAVITY * 4.0;
    // With a coefficient of 0.44 throughout, they would fall 98.4 % and 88 % as far.
    let (steel, plastic) = (fallen("structural_steel"), fallen("hdpe"));
    assert!(
        (0.86..0.90).contains(&(plastic / empty)) && (0.98..0.99).contains(&(steel / empty)),
        "{plastic} {steel} {empty}"
    );
}

#[test]
fn drag_is_left_out_where_the_formula_does_not_fit() {
    let library = Library::builtin().unwrap();
    let solid = piece(Shape::Sphere { radius: 0.01 }, "hdpe");
    let mut ball = high_up(solid.clone(), 0.0);
    ball.advance(0.1).unwrap();
    let drag = effect(&ball, "drag of the air");
    assert!(matches!(drag, Some(Treatment::Computed(_))));
    assert_eq!(effect(&ball, "sudden drop of the drag at high speed"), None);

    let tube = Shape::Tube {
        radius: 0.03,
        height: 0.1,
        wall: 0.002,
    };
    let bar = Shape::Box {
        size: [0.02, 0.02, 0.1],
    };
    let mut cross = Object::new("cross", "one", piece(bar, "hdpe"));
    let glue = Glue {
        material: "epoxy_adhesive".to_string(),
        thickness: 2e-4,
    };
    let joint = Joint::new(Spot::on(Side::Top), Spot::on(Side::Bottom), glue);
    let other = piece(bar, "hdpe");
    cross.glue("two", other, &joint, &library).unwrap();
    for object in [Object::from(piece(tube, "hdpe")), cross] {
        let mut scene = high_up(object, 0.0);
        scene.advance(0.5).unwrap();
        assert_eq!(scene.energy().lost_to_air.to_bits(), 0);
        assert!((scene.state().velocity[2] + 0.5 * GRAVITY).abs() < 1e-9);
        assert_eq!(effect(&scene, "drag of the air"), None);
        let named = effect(&scene, "drag and lift of the air");
        assert!(matches!(named, Some(Treatment::NotAvailable(_))));
    }

    // What turns on a hinge does not fly freely.
    let start = State::at([0.0, 0.0, 1.0], ROOM);
    let around = windless(Some(Floor::level("structural_steel", 0.0)));
    let mut swing = Scene::new(piece(bar, "hdpe"), start, around, library).unwrap();
    let pin = Hinge {
        at: [0.0, 0.0, 1.05],
        axis: [0.0, 1.0, 0.0],
        length: 0.02,
    };
    swing.hinge(0, None, pin).unwrap();
    swing.advance(0.1).unwrap();
    assert_eq!(effect(&swing, "drag of the air"), None);
}

/// The drag of a smooth ball drops at about 2e5, which the formula does not know.
#[test]
fn very_fast_objects_are_pointed_out() {
    let mut ball = high_up(
        piece(Shape::Sphere { radius: 0.2 }, "structural_steel"),
        0.0,
    );
    ball.advance(2.0).unwrap();
    let named = effect(&ball, "sudden drop of the drag at high speed");
    assert!(matches!(named, Some(Treatment::NotAvailable(_))));
}

/// An object that slides and comes to rest does so in air as well.
#[test]
fn air_does_not_keep_anything_from_resting() {
    let library = Library::builtin().unwrap();
    let start = State {
        velocity: [1.0, 0.0, 0.0],
        ..State::at([0.0, 0.0, 0.025], ROOM)
    };
    let around = windless(Some(Floor::level("structural_steel", 0.0)));
    let cube = piece(Shape::Box { size: [0.05; 3] }, "oak_along_grain");
    let mut cube = Scene::new(cube, start, around, library).unwrap();
    let pair = ("oak_along_grain", "structural_steel");
    for (property, value) in [
        (PairProperty::KineticFriction, 0.3),
        (PairProperty::Restitution, 0.4),
    ] {
        cube.assume_between(pair.0, pair.1, property, value)
            .unwrap();
    }
    cube.advance(2.0).unwrap();
    assert!(cube.is_at_rest());
    let energy = cube.energy();
    assert!(energy.lost_to_air > 0.0 && energy.lost_to_air < 0.01 * energy.lost_in_contact);
    assert!(energy.unexplained_motion().abs() < 1e-4 * energy.lost_in_contact);
}
