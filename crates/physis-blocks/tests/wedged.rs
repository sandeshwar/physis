//! Light things caught between heavy ones. Each scene here once stopped the run.

use physis_blocks::{
    Floor, Library, Object, PairProperty, Piece, Scene, Shape, State, Surroundings, Tolerances,
};

const STEEL: &str = "structural_steel";
const OAK: &str = "oak_along_grain";
const ROOM: f64 = 293.15;

/// A small oak board that leans by `lean` degrees on a steel floor, like a strut,
/// and a steel ball of 7 kg that comes down on its upper end, `along` from the
/// middle. Runs for 0.05 s.
fn hit_a_strut(lean: f64, along: f64, velocity: [f64; 3], restitution: f64, friction: [f64; 2]) {
    let library = Library::builtin().unwrap();
    let surroundings = Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        ..Surroundings::earth()
    };
    let mut scene = Scene::empty(surroundings, library.clone(), Tolerances::default()).unwrap();
    for (a, b) in [(STEEL, STEEL), (STEEL, OAK), (OAK, OAK)] {
        for (property, value) in [
            (PairProperty::Restitution, restitution),
            (PairProperty::StaticFriction, friction[0]),
            (PairProperty::KineticFriction, friction[1]),
        ] {
            scene.assume_between(a, b, property, value).unwrap();
        }
    }
    let (wide, high, radius) = (0.04, 0.1, 0.06);
    let angle = lean.to_radians();
    let (sin, cos) = angle.sin_cos();
    let board = Shape::Box {
        size: [wide, 0.02, high],
    };
    let middle = 0.5 * wide * sin + 0.5 * high * cos + 1e-4;
    let mut state = State::at([0.0, 0.0, middle], ROOM);
    state.orientation = [(0.5 * angle).cos(), 0.0, (0.5 * angle).sin(), 0.0];
    let object = |name, shape, material| {
        Object::new(name, "body", Piece::new(shape, material, &library).unwrap())
    };
    scene.add(object("board", board, OAK), state).unwrap();

    let above = 0.5 * high + radius + 1e-4;
    let at = [
        along * cos + above * sin,
        0.0,
        middle - along * sin + above * cos,
    ];
    let mut state = State::at(at, ROOM);
    state.velocity = velocity;
    let ball = Shape::Sphere { radius };
    scene.add(object("ball", ball, STEEL), state).unwrap();

    let masses = |scene: &Scene| -> f64 {
        let objects = 0..scene.count();
        objects.map(|index| scene.object(index).mass()).sum()
    };
    let before = masses(&scene);
    for _ in 0..50 {
        scene.advance(1e-3).unwrap();
    }
    assert!(!scene.hits().is_empty());
    assert!((masses(&scene) / before - 1.0).abs() < 1e-12);
    for index in 0..scene.count() {
        assert!(scene.state_of(index).position[2] > 0.0);
    }
    let energy = scene.energy();
    let unexplained = energy.unexplained_motion().abs() / energy.start;
    assert!(unexplained < 1e-9, "{unexplained}");
}

/// The solver went around in circles, because friction nearly holds the strut.
#[test]
fn a_strut_that_friction_nearly_holds_is_solved() {
    hit_a_strut(29.0, 0.006, [0.0, -2.0, -1.0], 0.4, [0.5, 0.4]);
}

/// A part of the board ends up between the ball and the floor.
#[test]
fn a_heavy_ball_is_lifted_off_a_splinter() {
    hit_a_strut(5.0, 0.004, [-3.0, -1.0, -3.0], 0.4, [0.5, 0.4]);
}

/// The ball, the board and the floor would all bounce at the same moment. That once
/// created 2.7 % of the energy.
#[test]
fn a_ball_on_a_strut_creates_no_energy() {
    hit_a_strut(9.0, 0.004, [0.0, 1.0, -3.0], 0.4, [0.5, 0.4]);
}

/// Hardly leaning, so that the ball crushes the board instead of tipping it.
#[test]
fn a_crushed_board_is_solved() {
    hit_a_strut(3.0, 0.002, [2.0, -1.0, -3.0], 0.2, [0.5, 0.5]);
}
