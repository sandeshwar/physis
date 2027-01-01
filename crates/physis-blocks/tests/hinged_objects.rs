//! Objects with parts that turn on hinges.

use std::path::Path;

use physis_blocks::language::Module;
use physis_blocks::{
    Floor, Glue, Hinge, Joint, Library, Object, PairProperty, Piece, Scene, Shape, Side, Spot,
    State, Surroundings, Swivel, Tolerances,
};

const OAK: &str = "oak_along_grain";
const CONCRETE: &str = "concrete_c30";
const ROOM: f64 = 293.15;
const G: f64 = 9.806_65;

fn library() -> Library {
    Library::builtin().unwrap()
}

fn board(size: [f64; 3]) -> Piece {
    Piece::new(Shape::Box { size }, OAK, &library()).unwrap()
}

fn empty() -> Scene {
    let surroundings = Surroundings {
        floor: Some(Floor::level(CONCRETE, 0.0)),
        ..Surroundings::earth()
    };
    let mut scene = Scene::empty(surroundings, library(), Tolerances::default()).unwrap();
    for (a, b) in [(OAK, OAK), (OAK, CONCRETE)] {
        for (property, value) in [
            (PairProperty::Restitution, 0.4),
            (PairProperty::StaticFriction, 0.5),
            (PairProperty::KineticFriction, 0.4),
        ] {
            scene.assume_between(a, b, property, value).unwrap();
        }
    }
    scene
}

fn glue() -> Glue {
    Glue {
        material: "pmma".to_string(),
        thickness: 2e-4,
    }
}

fn swivel(base: Spot, part: Spot, axis: [f64; 3]) -> Swivel {
    Swivel {
        base,
        part,
        gap: 0.012,
        turn: 0.0,
        axis,
        length: 0.2,
        open: 0.0,
    }
}

/// Two boards of 20 cm with a hinge between them, the second one turned up.
fn book(open: f64) -> Object {
    let mut book = Object::new("book", "left", board([0.2, 0.2, 0.01]));
    let (base, part) = (Spot::of("left", Side::Right), Spot::on(Side::Left));
    let hinge = Swivel {
        open,
        ..swivel(base, part, [0.0, -1.0, 0.0])
    };
    book.hang("right", board([0.2, 0.2, 0.01]), &hinge).unwrap();
    book
}

fn close(a: [f64; 3], b: [f64; 3], tolerance: f64) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() <= tolerance)
}

fn same(a: &State, b: &State) -> bool {
    let quaternion = (0..4).all(|k| (a.orientation[k] - b.orientation[k]).abs() < 1e-12);
    close(a.position, b.position, 1e-12)
        && close(a.velocity, b.velocity, 1e-12)
        && close(a.spin, b.spin, 1e-11)
        && quaternion
}

#[test]
fn a_hinged_part_starts_where_it_is_opened_to() {
    let flat = book(0.0);
    let (place, _) = flat.place_of("right").unwrap();
    assert!(close(place, [0.212, 0.0, 0.0], 1e-15), "{place:?}");
    // Turned up by a right angle around the middle of the gap.
    let (place, _) = book(90.0_f64.to_radians()).place_of("right").unwrap();
    assert!(close(place, [0.106, 0.0, 0.106], 1e-15), "{place:?}");
    assert!((flat.mass() - 2.0 * board([0.2, 0.2, 0.01]).mass()).abs() < 1e-15);
    assert!(close(flat.balance_point(), [0.106, 0.0, 0.0], 1e-15));
    let names: Vec<&str> = flat.pieces().map(|(name, _)| name).collect();
    assert_eq!(names, ["left", "right"]);
}

/// Hinges in an object are the hinges of a scene, so both move alike, also when
/// the whole is turned, moving and spinning.
#[test]
fn it_moves_like_two_objects_hinged_by_hand() {
    let angle = 0.4_f64;
    let (sin, cos) = (0.5 * angle).sin_cos();
    let start = State {
        position: [0.1, -0.2, 0.3],
        velocity: [0.5, 0.1, 0.0],
        spin: [0.0, 2.0, 1.0],
        orientation: [cos, sin, 0.0, 0.0],
        temperature_k: ROOM,
    };
    let book = book(1.0);
    let mut whole = empty();
    assert_eq!(whole.add(book.clone(), start).unwrap(), 0);
    assert_eq!(whole.find("book/right"), Some(1));

    let turn = |v: [f64; 3]| [v[0], cos2(angle, v), sin2(angle, v)];
    let middle = book.balance_point();
    let mut by_hand = empty();
    for name in ["left", "right"] {
        let (place, own) = book.place_of(name).unwrap();
        let arm = turn([0, 1, 2].map(|k| place[k] - middle[k]));
        let [x, y, z] = start.spin;
        let around = [
            y * arm[2] - z * arm[1],
            z * arm[0] - x * arm[2],
            x * arm[1] - y * arm[0],
        ];
        // The boards turn around y first, and then with the whole around x.
        let state = State {
            position: [0, 1, 2].map(|k| start.position[k] + arm[k]),
            velocity: [0, 1, 2].map(|k| start.velocity[k] + around[k]),
            orientation: [cos * own[0], sin * own[0], cos * own[2], sin * own[2]],
            ..start
        };
        let piece = Object::new(name, name, board([0.2, 0.2, 0.01]));
        by_hand.add(piece, state).unwrap();
    }
    let at = turn([0.106 - middle[0], -middle[1], -middle[2]]);
    let pin = Hinge {
        at: [0, 1, 2].map(|k| start.position[k] + at[k]),
        axis: turn([0.0, -1.0, 0.0]),
        length: 0.2,
    };
    by_hand.hinge(1, Some(0), pin).unwrap();

    // In the air both are the same but for rounding, which differs because the
    // parts of the whole keep its axes. Hits and the last settling magnify it.
    for _ in 0..5 {
        whole.advance(0.1).unwrap();
        by_hand.advance(0.1).unwrap();
        let tolerance = if whole.hits().is_empty() { 1e-9 } else { 1e-5 };
        let alike = (0..2).all(|index| {
            let (a, b) = (whole.state_of(index), by_hand.state_of(index));
            close(a.position, b.position, tolerance)
        });
        assert!(alike, "{:?} {:?}", whole.state_of(1), by_hand.state_of(1));
    }
    assert!(!whole.hits().is_empty());
    assert_eq!(whole.hits().len(), by_hand.hits().len());
}

fn cos2(angle: f64, v: [f64; 3]) -> f64 {
    angle.cos() * v[1] - angle.sin() * v[2]
}

fn sin2(angle: f64, v: [f64; 3]) -> f64 {
    angle.sin() * v[1] + angle.cos() * v[2]
}

/// The same objects built inside larger ones: a hinge on a part that hangs on a
/// hinge itself, and a hinged object glued to something.
#[test]
fn hinged_objects_can_be_parts_of_larger_ones() {
    let plate = board([0.2, 0.2, 0.01]);
    let mut screen = Object::new("screen", "first", plate.clone());
    let base = Spot::of("first", Side::Right);
    let axis = [0.0, -1.0, 0.0];
    let hinge = swivel(base, Spot::of("left", Side::Left), axis);
    screen.hang("rest", book(0.0), &hinge).unwrap();
    let names: Vec<&str> = screen.pieces().map(|(name, _)| name).collect();
    assert_eq!(names, ["first", "rest/left", "rest/right"]);
    let (last, _) = screen.place_of("rest/right").unwrap();
    assert!(close(last, [0.424, 0.0, 0.0], 1e-15), "{last:?}");

    // A knob on the part that turns, and the whole on a foot.
    let knob = board([0.02, 0.02, 0.02]);
    let joint = Joint::new(
        Spot::of("rest/right", Side::Top),
        Spot::on(Side::Bottom),
        glue(),
    );
    screen.glue("knob", knob, &joint, &library()).unwrap();
    let mut stand = Object::new("stand", "foot", board([0.1, 0.1, 0.1]));
    let joint = Joint::new(Spot::on(Side::Top), Spot::of("first", Side::Bottom), glue());
    stand.glue("screen", screen, &joint, &library()).unwrap();

    let mut scene = empty();
    let height = -stand.lowest([1.0, 0.0, 0.0, 0.0]);
    let start = State::at([0.0, 0.0, height], ROOM);
    let mass = stand.mass();
    assert_eq!(scene.add(stand, start).unwrap(), 0);
    let names: Vec<&str> = (0..scene.count()).map(|k| scene.object(k).name()).collect();
    assert_eq!(
        names,
        ["stand", "stand/screen/rest", "stand/screen/rest/right"]
    );
    let pieces: Vec<&str> = scene.object(2).pieces().map(|(name, _)| name).collect();
    assert_eq!(pieces, ["screen/rest/right", "screen/knob"]);
    let held: Vec<[String; 2]> = (scene.hinges().iter()).map(|h| h.between.clone()).collect();
    assert_eq!(held.len(), 2);
    assert!(held[0].contains(&"stand".to_string()) && held[0].contains(&names_of(&scene, 1)));
    assert!(held[1].contains(&names_of(&scene, 1)) && held[1].contains(&names_of(&scene, 2)));
    let sum: f64 = (0..3).map(|k| scene.object(k).mass()).sum();
    assert!((sum - mass).abs() < 1e-15 * mass.max(1.0));

    // The boards swing down.
    scene.advance(0.12).unwrap();
    // The pins hold.
    let gap = |a: (usize, [f64; 3]), b: (usize, [f64; 3])| {
        let (a, b) = (scene.world_point(a.0, a.1), scene.world_point(b.0, b.1));
        close(a, b, 1e-6)
    };
    for (pin, [a, b]) in [(0.106, [0, 1]), (0.106 + 0.212, [1, 2])] {
        // All parts keep the coordinates of the whole.
        let point = [pin, 0.0, 0.05 + 2e-4 + 0.005];
        assert!(gap((a, point), (b, point)), "{pin}");
    }
    // They land hard enough to lose an edge, and no energy appears.
    scene.advance(0.4).unwrap();
    assert_eq!(scene.hinges().len(), 2);
    let energy = scene.energy();
    assert!(energy.unexplained_motion().abs() < 1e-3 * energy.start);
}

fn names_of(scene: &Scene, index: usize) -> String {
    scene.object(index).name().to_string()
}

fn chest() -> Module {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/blocks/chest.phys");
    let source = std::fs::read_to_string(&path).unwrap();
    Module::new(&path, &source, library()).unwrap()
}

/// The lid falls around the pin, so it meets the front with the speed that the
/// height of its balance point gives.
#[test]
fn a_lid_falls_shut_and_stays_shut() {
    let mut run = chest().scene("Shut").unwrap();
    let scene = &mut run.scene;
    assert_eq!(
        (scene.find("chest"), scene.find("chest/lid")),
        (Some(0), Some(1))
    );
    let pin = scene.hinges()[0].position;
    let lid = scene.object(1);
    let (mass, [about, ..]) = (lid.mass(), lid.inertia());
    let first = scene.state_of(1).position;
    let arm = (first[1] - pin[1]).hypot(first[2] - pin[2]);
    scene.advance(run.duration).unwrap();

    let hit = &scene.hits()[0];
    assert!(hit.between.contains(&"chest/front".to_string()), "{hit:?}");
    // Height of the balance point at the hit: the lid lies 1 mm lower there than
    // where it starts, so the angle below level follows from the gap.
    let last = scene.state_of(1).position;
    let fall = mass * G * (first[2] - last[2]);
    // `inertia` is along the axes of the object, and the pin lies along x.
    let spin = (2.0 * fall / (about + mass * arm * arm)).sqrt();
    let reach = (hit.position[1] - pin[1]).hypot(hit.position[2] - pin[2]);
    assert!((hit.speed / (spin * reach) - 1.0).abs() < 2e-3, "{hit:?}");

    assert!(scene.breaks().is_empty() && scene.is_at_rest());
    let energy = scene.energy();
    assert!(energy.unexplained_motion().abs() < 1e-4 * energy.start);
}

/// Names in a file reach the parts on hinges.
#[test]
fn a_file_can_warm_and_hang_a_hinged_part() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/blocks/test.phys");
    let source = "import \"chest.phys\"
        scene S for 1<s> {
            floor: concrete_c30
            temperature: 293.15<K>
            place chest = Chest() {
                at: (0, 0, 1)<m>, lid.temperature: 320<K>, back.temperature: 300<K>
            }
            hinge chest.lid.front to floor { axis: (1, 0, 0), length: 5<cm> }
        }";
    let module = Module::new(&path, source, library()).unwrap();
    let scene = module.scene("S").unwrap().scene;
    assert!((scene.state_of(1).temperature_k - 320.0).abs() < 1e-9);
    assert!(scene.state_of(0).temperature_k < 300.0);
    let hinges = scene.hinges();
    assert_eq!(hinges[1].between, ["floor", "chest/lid"]);
}

#[test]
fn a_hinge_that_does_not_fit_is_an_error() {
    let plate = || board([0.2, 0.2, 0.01]);
    let base = || Spot::of("left", Side::Right);
    let good = swivel(base(), Spot::on(Side::Left), [0.0, 1.0, 0.0]);
    let mut object = Object::new("book", "left", plate());
    let untouched = object.clone();
    for (wrong, part, message) in [
        (
            Swivel {
                gap: 0.0,
                ..good.clone()
            },
            "x",
            "a gap and a length",
        ),
        (
            Swivel {
                length: -1.0,
                ..good.clone()
            },
            "x",
            "a gap and a length",
        ),
        (
            Swivel {
                axis: [0.0; 3],
                ..good.clone()
            },
            "x",
            "a direction",
        ),
        (
            Swivel {
                open: f64::NAN,
                ..good.clone()
            },
            "x",
            "finite angles",
        ),
        (
            Swivel {
                base: Spot::of("lid", Side::Top),
                ..good.clone()
            },
            "x",
            "no piece lid",
        ),
        (good.clone(), "left", "already has a left"),
        // Folded back by half a turn, it would lie in the other board.
        (
            Swivel {
                open: std::f64::consts::PI,
                ..good.clone()
            },
            "x",
            "take up the same space",
        ),
    ] {
        let error = object.hang(part, plate(), &wrong).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
        assert_eq!(object, untouched);
    }
    // A hinge needs something that turns as a whole on its side.
    let by = Swivel {
        part: Spot::of("right", Side::Right),
        ..good
    };
    let error = object.hang("x", book(0.0), &by).unwrap_err().to_string();
    assert!(error.contains("not on another hinge"), "{error}");
    // Names must be free, and nothing of an object that does not fit stays.
    let mut scene = empty();
    scene
        .add(
            Object::new("book/right", "a", plate()),
            State::at([0.0, 0.0, 9.0], ROOM),
        )
        .unwrap();
    assert!(
        scene
            .add(book(0.0), State::at([0.0, 0.0, 1.0], ROOM))
            .is_err()
    );
    assert_eq!(scene.count(), 1);
}

/// Each part starts at its place in the whole, in the directions of the whole.
#[test]
fn parts_start_at_their_places() {
    let mut scene = empty();
    let book = book(0.5);
    let start = State::at([0.0, 0.0, 1.0], ROOM);
    scene.add(book.clone(), start).unwrap();
    for (index, name) in ["left", "right"].into_iter().enumerate() {
        let (place, orientation) = book.place_of(name).unwrap();
        let middle = book.balance_point();
        let position = [0, 1, 2].map(|k| start.position[k] + place[k] - middle[k]);
        // The body of a part has the axes of the whole.
        assert!((orientation[2].abs() > 0.1) == (index == 1));
        assert!(same(&scene.state_of(index), &State { position, ..start }));
    }
}
