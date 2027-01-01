//! Tubes: things with a hole, on their own and as parts of objects.

use physis_blocks::{
    Air, Effect, Failure, Floor, Glue, Joint, Library, Object, PairProperty, Piece, Scene, Shape,
    Side, Spot, State, Surroundings, Tolerances, Treatment,
};

const STEEL: &str = "structural_steel";
const CERAMIC: &str = "alumina_ceramic";
const ROOM: f64 = 293.15;

fn library() -> Library {
    Library::builtin().unwrap()
}

fn piece(shape: Shape, material: &str) -> Piece {
    Piece::new(shape, material, &library()).unwrap()
}

fn joint(base: Spot, part: Side, material: &str) -> Joint {
    let glue = Glue {
        material: material.to_string(),
        thickness: 1e-4,
    };
    Joint::new(base, Spot::on(part), glue)
}

fn on_steel() -> Surroundings {
    Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        ..Surroundings::earth()
    }
}

fn empty(surroundings: Surroundings) -> Scene {
    let mut scene = Scene::empty(surroundings, library(), Tolerances::default()).unwrap();
    for (a, b) in [(STEEL, STEEL), (STEEL, CERAMIC), (CERAMIC, CERAMIC)] {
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

fn treatment<'a>(effects: &'a [Effect], name: &str) -> &'a Treatment {
    let found = effects.iter().find(|effect| effect.name == name);
    &found.unwrap_or_else(|| panic!("no {name}")).treatment
}

const RING: Shape = Shape::Tube {
    radius: 0.05,
    height: 0.1,
    wall: 0.01,
};
const BALL: Shape = Shape::Sphere { radius: 0.03 };

/// A steel cup: a tube on a round plate of the same size.
fn cup() -> Object {
    let plate = Shape::Cylinder {
        radius: 0.05,
        height: 0.01,
    };
    let mut cup = Object::new("cup", "base", piece(plate, STEEL));
    let joint = joint(Spot::on(Side::Top), Side::Bottom, STEEL);
    cup.glue("wall", piece(RING, STEEL), &joint, &library())
        .unwrap();
    cup
}

/// The ball does not notice the tube around it, and the tube does not notice the
/// ball.
#[test]
fn a_ball_falls_through_a_tube_without_touching_it() {
    let drop = State::at([0.005, 0.0, 0.3], ROOM);
    let mut free = empty(on_steel());
    let alone = free.add(piece(BALL, STEEL), drop).unwrap();
    let mut scene = empty(on_steel());
    let ball = scene.add(piece(BALL, STEEL), drop).unwrap();
    let tube = Object::new("tube", "tube", piece(RING, CERAMIC));
    let start = State::at([0.0, 0.0, 0.05], ROOM);
    let tube = scene.add(tube, start).unwrap();
    // Inside the tube, on the way down and at the lowest point.
    for _ in 0..3 {
        free.advance(0.1).unwrap();
        scene.advance(0.1).unwrap();
        let (got, expected) = (scene.state_of(ball), free.state_of(alone));
        for k in 0..3 {
            assert!((got.position[k] - expected.position[k]).abs() < 1e-9);
            assert!((got.velocity[k] - expected.velocity[k]).abs() < 1e-6);
        }
    }
    let standing = scene.state_of(tube).position;
    assert!((standing[2] - 0.05).abs() < 1e-6 && standing[0].abs() < 1e-6);
}

/// Dropped into a cup, a ball ends on the bottom inside, and it does not leave
/// when it rolls against the wall.
#[test]
fn a_cup_holds_a_ball() {
    let mut scene = empty(on_steel());
    let cup = cup();
    let low = cup.lowest([1.0, 0.0, 0.0, 0.0]);
    let balance = cup.balance_point();
    let start = State::at([0.0, 0.0, -low], ROOM);
    let cup = scene.add(cup, start).unwrap();
    let start = State {
        velocity: [0.3, 0.0, 0.0],
        ..State::at([0.0, 0.0, 0.08], ROOM)
    };
    let ball = scene.add(piece(BALL, STEEL), start).unwrap();
    for _ in 0..10 {
        scene.advance(0.1).unwrap();
        let (ball, cup) = (scene.state_of(ball).position, scene.state_of(cup).position);
        // The bottom inside is 1 cm above the floor, and the hole leaves the
        // middle of the ball 1 cm of room to each side.
        assert!(ball[2] > 0.04 - 1e-6 && ball[2] < 0.081, "{ball:?}");
        let away = (ball[0] - cup[0]).hypot(ball[1] - cup[1]);
        assert!(away < 0.01 + 1e-6, "{away}");
        assert!((cup[2] + low).abs() < 2e-3, "{cup:?} {balance:?}");
    }
    assert!((scene.state_of(ball).position[2] - 0.04).abs() < 1e-4);
    let energy = scene.report().energy;
    let unexplained = energy.unexplained_motion();
    assert!(unexplained.abs() < 1e-2 * energy.start, "{unexplained} J");
}

/// Rings of glue: the mass adds up, a hole is no place to glue to, and a ring
/// can lie on a ring.
#[test]
fn glue_needs_the_ring_and_not_the_hole() {
    let library = library();
    let cup = cup();
    let steel = |shape: Shape| piece(shape, STEEL).mass();
    let plate = Shape::Cylinder {
        radius: 0.05,
        height: 0.01,
    };
    let film = Shape::Tube {
        radius: 0.05,
        height: 1e-4,
        wall: 0.01,
    };
    let expected = steel(plate) + steel(RING) + steel(film);
    assert!((cup.mass() / expected - 1.0).abs() < 1e-12);

    let on_rim = |shift: [f64; 2]| Spot::on(Side::Top).shifted(shift);
    let box_of = |size: [f64; 3]| Shape::Box { size };
    let disc = |radius: f64| Shape::Cylinder {
        radius,
        height: 0.02,
    };
    let ring = |radius: f64, wall: f64| Shape::Tube {
        radius,
        height: 0.02,
        wall,
    };
    for (shape, shift, fits) in [
        // A small post on the rim, and one that hangs over the hole or outside.
        (box_of([0.006, 0.01, 0.02]), [0.045, 0.0], true),
        (box_of([0.006, 0.01, 0.02]), [0.042, 0.0], false),
        (box_of([0.006, 0.01, 0.02]), [0.048, 0.0], false),
        (box_of([0.006, 0.01, 0.02]), [0.0, 0.0], false),
        (disc(0.004), [0.0, -0.045], true),
        (disc(0.004), [0.0, -0.043], false),
        // Neither side covers the other where a lid is smaller than the tube.
        (disc(0.045), [0.0, 0.0], false),
        (disc(0.05), [0.0, 0.0], true),
        (box_of([0.1, 0.1, 0.02]), [0.0, 0.0], true),
        (ring(0.05, 0.01), [0.0, 0.0], true),
        (ring(0.05, 0.01), [1e-3, 0.0], false),
        (ring(0.048, 0.006), [1e-3, 0.0], true),
        (ring(0.06, 0.03), [5e-3, 0.0], true),
        (ring(0.048, 0.01), [0.0, 0.0], false),
    ] {
        let mut object = Object::from(piece(RING, STEEL));
        let joint = joint(on_rim(shift), Side::Bottom, STEEL);
        let result = object.glue("part", piece(shape, STEEL), &joint, &library);
        assert_eq!(result.is_ok(), fits, "{shape:?} {shift:?}: {result:?}");
    }
    let mut object = Object::from(piece(RING, STEEL));
    let joint = joint(Spot::on(Side::Right), Side::Bottom, STEEL);
    let error = object.glue("part", piece(disc(0.01), STEEL), &joint, &library);
    let error = error.unwrap_err().to_string();
    assert!(error.contains("no flat side Right"), "{error}");
}

/// A long tube that falls flat onto two blocks breaks as a hollow bar, into
/// shorter tubes with the same wall.
#[test]
fn a_long_tube_breaks_into_tubes() {
    let long = Shape::Tube {
        radius: 0.01,
        height: 0.6,
        wall: 0.002,
    };
    let tube = piece(long, CERAMIC);
    let mass = tube.mass();
    let mut scene = empty(on_steel());
    let block = Shape::Box { size: [0.05; 3] };
    for (name, x) in [("left", -0.2), ("right", 0.2)] {
        let at = State::at([x, 0.0, 0.025], ROOM);
        let block = Object::new(name, "block", piece(block, STEEL));
        scene.add(block, at).unwrap();
    }
    let quarter = std::f64::consts::FRAC_1_SQRT_2;
    let start = State {
        orientation: [quarter, 0.0, quarter, 0.0],
        ..State::at([0.0, 0.0, 1.0], ROOM)
    };
    scene.add(tube, start).unwrap();
    scene.advance(0.45).unwrap();
    let report = scene.report();
    assert!(!report.breaks.is_empty());
    assert!(
        report
            .breaks
            .iter()
            .all(|found| found.load.failure == Failure::Breaks)
    );
    let mut found = (0.0, 0.0);
    for index in 2..scene.count() {
        for (_, part) in scene.object(index).pieces() {
            let Shape::Tube {
                radius,
                height,
                wall,
            } = part.shape()
            else {
                panic!("{:?}", part.shape());
            };
            assert_eq!((radius, wall), (0.01, 0.002));
            found = (found.0 + height, found.1 + part.mass());
        }
    }
    assert!((found.0 - 0.6).abs() < 1e-12 && (found.1 / mass - 1.0).abs() < 1e-12);
    // What this leaves out is said.
    let limits: Vec<&String> = report
        .effects
        .iter()
        .filter(|effect| effect.name == WALLS)
        .filter_map(|effect| match &effect.treatment {
            Treatment::NotAvailable(why) => Some(why),
            _ => None,
        })
        .collect();
    assert!(
        limits.iter().any(|why| why.contains("four times")),
        "{limits:?}"
    );
}

const WALLS: &str = "walls that give way where they are hit";

/// A ring that falls onto steel from `height` with its axis turned by `tilt` from
/// upright, shortly after it has landed.
fn landed(shape: Shape, material: &str, tilt: f64, height: f64) -> Scene {
    let Shape::Tube {
        radius,
        height: length,
        ..
    } = shape
    else {
        panic!("a tube");
    };
    let (sin, cos) = (0.5 * tilt).sin_cos();
    let low = radius * tilt.sin() + 0.5 * length * tilt.cos();
    let start = State {
        orientation: [cos, sin, 0.0, 0.0],
        ..State::at([0.0, 0.0, low + height], 300.0)
    };
    let surroundings = Surroundings {
        air: Some(Air {
            temperature_k: ROOM,
            heat_transfer: 10.0,
        }),
        ..on_steel()
    };
    let mut scene = empty(surroundings);
    scene.add(piece(shape, material), start).unwrap();
    let fall = (2.0 * height / 9.80665).sqrt();
    scene.advance(fall + 0.01).unwrap();
    scene
}

fn hardest(scene: &Scene) -> f64 {
    let shares = scene.loads().iter().map(|load| load.share);
    shares.fold(0.0, f64::max)
}

/// The wall of a cup is too short for a bar, but it is judged where it is hit.
/// Landing on all of its rim at once is the gentlest way, although the solver
/// reports only four points of it and shares the force between them at random.
#[test]
fn a_short_tube_is_judged_where_it_is_hit() {
    let load = |tilt: f64| {
        let scene = landed(RING, CERAMIC, tilt, 0.15);
        assert!(scene.breaks().is_empty(), "{tilt}");
        hardest(&scene)
    };
    let [flat, nearly, tilted] = [0.0, 1e-4, 0.02].map(load);
    assert!(flat > 0.05 && flat < 0.3, "{flat}");
    assert!(flat < nearly && nearly < tilted, "{flat} {nearly} {tilted}");
    let report = landed(RING, CERAMIC, 0.0, 0.15).report();
    let Treatment::Computed(how) = treatment(&report.effects, WALLS) else {
        panic!("the wall is not looked at");
    };
    assert!(how.contains("shells"), "{how}");
    let names = report.effects.iter().map(|effect| effect.name);
    assert!(!names.into_iter().any(|name| name.contains("stocky")));
}

/// The wall of a cup.
const WALL: Shape = Shape::Tube {
    radius: 0.04,
    height: 0.08,
    wall: 0.005,
};

/// A ceramic ring that falls hard onto its side gets a slit first, which leaves
/// it in one piece, and then falls into shards. Nothing gets lost.
#[test]
fn a_ring_cracks_into_shards() {
    let whole = piece(WALL, CERAMIC);
    let scene = landed(WALL, CERAMIC, 1.5, 3.0);
    let breaks = scene.breaks();
    assert!(breaks.len() > 1, "{}", breaks.len());
    assert_eq!(breaks[0].into.len(), 1);
    assert!(breaks.iter().any(|found| found.into.len() == 2));
    assert!(breaks.iter().all(|found| {
        found.load.failure == Failure::Breaks && found.load.share >= 1.0 && found.at.is_some()
    }));
    assert!(breaks.iter().all(|found| found.crack_energy.is_some()));
    let (mut mass, mut area) = (0.0, 0.0);
    for index in 0..scene.count() {
        for (_, part) in scene.object(index).pieces() {
            let Shape::Shard {
                radius,
                height,
                wall,
                arc,
            } = part.shape()
            else {
                panic!("{:?}", part.shape());
            };
            assert_eq!((radius, wall), (0.04, 0.005));
            mass += part.mass();
            area += arc * height;
        }
    }
    assert!((mass / whole.mass() - 1.0).abs() < 1e-12);
    assert!((area / (std::f64::consts::TAU * 0.08) - 1.0).abs() < 1e-12);
    let energy = scene.energy();
    assert!(energy.unexplained_motion().abs() < 1e-3 * energy.start);
    assert!(energy.heat_to_air > 1.0);
    assert!(energy.unexplained_heat().abs() < 1e-6 * energy.heat_to_air);
}

/// A slit wall stays on its base, and what breaks off takes its glue along.
#[test]
fn a_cracked_wall_stays_glued_to_its_base() {
    let plate = Shape::Cylinder {
        radius: 0.04,
        height: 0.005,
    };
    let mut cup = Object::new("cup", "base", piece(plate, CERAMIC));
    let joint = joint(Spot::on(Side::Top), Side::Bottom, CERAMIC);
    cup.glue("wall", piece(WALL, CERAMIC), &joint, &library())
        .unwrap();
    let mass = cup.mass();
    let half = std::f64::consts::FRAC_1_SQRT_2;
    let start = State {
        orientation: [half, half, 0.0, 0.0],
        ..State::at([0.0, 0.0, 2.04], ROOM)
    };
    let mut scene = empty(on_steel());
    scene.add(cup, start).unwrap();
    scene.advance(0.65).unwrap();
    let breaks = scene.breaks();
    assert!(!breaks.is_empty());
    assert!(breaks[0].load.of.contains("wall"), "{:?}", breaks[0]);
    let shards = |object: &Object| {
        let pieces = object.pieces();
        pieces
            .filter(|(_, part)| matches!(part.shape(), Shape::Shard { .. }))
            .count()
    };
    let base = (0..scene.count())
        .map(|index| scene.object(index))
        .find(|object| object.piece("base").is_some())
        .unwrap();
    assert!(shards(base) > 0);
    let now: f64 = (0..scene.count()).map(|k| scene.object(k).mass()).sum();
    assert!((now / mass - 1.0).abs() < 1e-12);
}

/// Steel bends instead. That is reported, and the shape stays as it was.
#[test]
fn a_metal_wall_only_bends() {
    let scene = landed(WALL, STEEL, 1.5, 3.0);
    assert!(scene.breaks().is_empty());
    let load = scene
        .loads()
        .iter()
        .max_by(|a, b| a.share.total_cmp(&b.share));
    let load = load.unwrap();
    assert!(
        load.failure == Failure::Bends && load.share > 1.0,
        "{load:?}"
    );
    let report = scene.report();
    let Treatment::NotAvailable(why) = treatment(&report.effects, WALLS) else {
        panic!("bending changes the shape");
    };
    assert!(why.contains("stays as it was"), "{why}");
}

/// Air reaches the hole: a thin wide tube cools like a plate with two sides, at
/// `exp(-2 h t / (ρ c w))` with a small part for its ends.
#[test]
fn a_tube_cools_on_both_sides() {
    let shape = Shape::Tube {
        radius: 0.05,
        height: 0.1,
        wall: 0.002,
    };
    let surroundings = Surroundings {
        air: Some(Air {
            temperature_k: 293.15,
            heat_transfer: 20.0,
        }),
        floor: None,
        ..Surroundings::earth()
    };
    let steel = piece(shape, STEEL);
    let capacity = steel.mass() * steel.material().require("specific_heat").unwrap().value;
    let mut scene = empty(surroundings);
    scene.add(steel, State::at([0.0; 3], 393.15)).unwrap();
    scene.advance(100.0).unwrap();
    let sides = 2.0 * std::f64::consts::PI * (0.05 + 0.048) * 0.1;
    let ends = 2.0 * std::f64::consts::PI * (0.05 * 0.05 - 0.048 * 0.048);
    let expected = 293.15 + 100.0 * (-20.0 * (sides + ends) * 100.0 / capacity).exp();
    let got = scene.state().temperature_k;
    assert!((got - expected).abs() < 0.05, "{got} should be {expected}");
}
