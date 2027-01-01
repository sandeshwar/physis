//! Objects made of glued pieces, and several objects that hit each other.

use physis_blocks::{
    Air, BlockError, Floor, Glue, Joint, Library, Object, PairProperty, Piece, Scene, Shape, Side,
    Spot, State, Surroundings, Tolerances,
};

const STEEL: &str = "structural_steel";
const OAK: &str = "oak_along_grain";
const ROOM: f64 = 293.15;
const G: f64 = 9.806_65;

fn library() -> Library {
    Library::builtin().unwrap()
}

fn piece(shape: Shape, material: &str) -> Piece {
    Piece::new(shape, material, &library()).unwrap()
}

fn glue(material: &str, thickness: f64) -> Glue {
    Glue {
        material: material.to_string(),
        thickness,
    }
}

fn on_steel() -> Surroundings {
    Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        ..Surroundings::earth()
    }
}

fn no_gravity() -> Surroundings {
    Surroundings {
        gravity: [0.0; 3],
        ..Surroundings::earth()
    }
}

#[track_caller]
fn assert_close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance,
        "{got} is not within {tolerance} of {expected}"
    );
}

/// A bar cut in two, with a layer of its own material in the cut.
fn glued_bar(size: [f64; 3], layer: f64) -> Object {
    let half = Shape::Box {
        size: [size[0], size[1], 0.5 * (size[2] - layer)],
    };
    let mut bar = Object::new("bar", "lower", piece(half, STEEL));
    let joint = Joint::new(
        Spot::on(Side::Top),
        Spot::on(Side::Bottom),
        glue(STEEL, layer),
    );
    bar.glue("upper", piece(half, STEEL), &joint, &library())
        .unwrap();
    bar
}

/// Steel head on an oak handle; the layer is oak too, as the library has no
/// glue.
fn hammer() -> Object {
    named_hammer("hammer")
}

fn named_hammer(name: &str) -> Object {
    let handle = Shape::Cylinder {
        radius: 0.015,
        height: 0.3,
    };
    let head = Shape::Box {
        size: [0.1, 0.03, 0.03],
    };
    let mut hammer = Object::new(name, "handle", piece(handle, OAK));
    let joint = Joint::new(
        Spot::of("handle", Side::Top),
        Spot::on(Side::Bottom),
        glue(OAK, 2e-4),
    );
    hammer
        .glue("head", piece(head, STEEL), &joint, &library())
        .unwrap();
    hammer
}

#[test]
fn a_glued_bar_weighs_and_balances_like_the_whole_bar() {
    let size = [0.03, 0.02, 0.3];
    let whole = Object::from(piece(Shape::Box { size }, STEEL));
    let glued = glued_bar(size, 1e-3);
    assert_close(glued.mass(), whole.mass(), 1e-15 * 4.0 * whole.mass());
    // The object's coordinates start at the lower half.
    let [x, y, z] = glued.balance_point();
    assert!(x == 0.0 && y == 0.0);
    assert_close(z, 0.5 * (0.3 - 0.1495), 1e-16);
    for (a, b) in glued.inertia().into_iter().zip(whole.inertia()) {
        assert_close(a, b, 1e-14 * whole.inertia()[0]);
    }
}

/// Tumbling through the air, both follow the same path until the first hit.
/// After it, only their totals are compared, because small differences grow.
#[test]
fn a_glued_bar_moves_like_the_whole_bar() {
    let size = [0.03, 0.02, 0.3];
    let mut start = State::at([0.0, 0.0, 0.6], ROOM);
    start.velocity = [0.3, 0.1, 1.0];
    start.spin = [3.0, 2.0, 1.0];
    let objects = [
        Object::from(piece(Shape::Box { size }, STEEL)),
        glued_bar(size, 1e-3),
    ];
    let mut scenes = objects.map(|object| {
        let mut scene = Scene::new(object, start, on_steel(), library()).unwrap();
        scene.assume(PairProperty::Restitution, 0.6).unwrap();
        scene
    });
    while scenes[0].hits().is_empty() {
        let [whole, glued] = scenes.each_ref().map(Scene::state);
        for axis in 0..3 {
            assert_close(glued.position[axis], whole.position[axis], 1e-13);
            assert_close(glued.velocity[axis], whole.velocity[axis], 1e-13);
            assert_close(glued.spin[axis], whole.spin[axis], 1e-11);
        }
        for scene in &mut scenes {
            scene.advance(0.01).unwrap();
        }
    }
    let [whole, glued] = scenes.each_ref().map(|scene| scene.hits()[0].clone());
    assert!(whole.time > 0.4);
    assert_close(glued.time, whole.time, 1e-11);
    assert_close(glued.speed, whole.speed, 1e-10);
    assert_close(glued.impulse, whole.impulse, 1e-9);
    assert_close(glued.energy_lost, whole.energy_lost, 1e-9);
    for scene in &mut scenes {
        scene.advance(10.0).unwrap();
        assert!(scene.is_at_rest());
        let energy = scene.energy();
        assert_close(energy.unexplained_motion() / energy.start, 0.0, 1e-6);
    }
    // Both come to rest on a long side, with the same energy left.
    let [whole, glued] = scenes.each_ref().map(|scene| scene.energy().potential);
    assert_close(glued, whole, 1e-3 * scenes[0].energy().start);
}

#[test]
fn a_hammer_adds_up_from_its_pieces() {
    let hammer = hammer();
    let handle = hammer.piece("handle").unwrap().mass();
    let head = hammer.piece("head").unwrap().mass();
    assert_close(head, 7850.0 * 0.1 * 0.03 * 0.03, 1e-12);
    let layer = hammer.mass() - handle - head;
    let density = handle / (std::f64::consts::PI * 0.015 * 0.015 * 0.3);
    let expected = density * std::f64::consts::PI * 0.015 * 0.015 * 2e-4;
    assert_close(layer, expected, 1e-12);
    // It balances close to the head, on the axis of the handle.
    let (place, _) = hammer.place_of("head").unwrap();
    assert_close(place[2], 0.15 + 2e-4 + 0.015, 1e-15);
    let balance = hammer.balance_point();
    let level = (head * place[2] + layer * 0.1501) / hammer.mass();
    assert!(balance[0].abs() < 1e-15 && balance[1].abs() < 1e-15);
    assert_close(balance[2], level, 1e-12);
    assert!(balance[2] > 0.08);
    // About the handle's axis, both parts turn around their own middle.
    let turning = 0.5 * (handle + layer) * 0.015 * 0.015 + head * (0.01 + 0.0009) / 12.0;
    assert_close(hammer.inertia()[2], turning, 1e-12);
}

/// Each piece meets the floor with its own material.
#[test]
fn a_hammer_uses_the_values_of_the_piece_that_hits() {
    // Head down: the first hit is steel on steel, which the library knows.
    let mut start = State::at([0.0, 0.0, 1.0], ROOM);
    start.orientation = [0.0, 1.0, 0.0, 0.0];
    let mut scene = Scene::new(hammer(), start, on_steel(), library()).unwrap();
    let stopped = scene.advance(3.0).unwrap_err();
    let first = &scene.hits()[0];
    assert_eq!(first.between, ["floor", "hammer/head"]);
    assert_eq!(first.restitution, 0.62);
    let depth = hammer().place_of("head").unwrap().0[2] + 0.015 - hammer().balance_point()[2];
    assert_close(first.speed, (2.0 * G * (1.0 - depth)).sqrt(), 1e-9);
    assert!(matches!(stopped, BlockError::Material(_)), "{stopped}");

    // Handle down, from a height that does not break it: nobody has measured
    // how oak bounces off steel.
    let start = State::at([0.0, 0.0, 0.5], ROOM);
    let mut scene = Scene::new(hammer(), start, on_steel(), library()).unwrap();
    let stopped = scene.advance(3.0).unwrap_err();
    assert!(stopped.to_string().contains("restitution"), "{stopped}");
    assert!(stopped.to_string().contains(OAK), "{stopped}");
    assert!(scene.hits().is_empty());
    // Two pairs of materials can touch, so the value must say which it is for.
    let vague = scene.assume(PairProperty::Restitution, 0.4).unwrap_err();
    assert!(vague.to_string().contains("assume_between"), "{vague}");
    scene
        .assume_between(STEEL, OAK, PairProperty::Restitution, 0.4)
        .unwrap();
    scene
        .assume_between(STEEL, STEEL, PairProperty::Restitution, 0.7)
        .unwrap();
    scene.advance(5.0).unwrap();
    assert_eq!(scene.hits()[0].between, ["floor", "hammer/handle"]);
    assert_eq!(scene.hits()[0].restitution, 0.4);
    assert!(scene.is_at_rest());
    let energy = scene.energy();
    assert_close(energy.unexplained_motion() / energy.start, 0.0, 1e-3);
}

/// A table is an object of glued legs, and a lamp on it is an object too.
#[test]
fn an_object_is_a_block_of_a_larger_one() {
    let library = library();
    let leg = piece(
        Shape::Box {
            size: [0.05, 0.05, 0.7],
        },
        OAK,
    );
    let top = Shape::Box {
        size: [1.2, 0.8, 0.03],
    };
    let mut table = Object::new("table", "top", piece(top, OAK));
    for (name, x, y) in [
        ("leg 1", -0.5, -0.3),
        ("leg 2", 0.5, -0.3),
        ("leg 3", 0.5, 0.3),
        ("leg 4", -0.5, 0.3),
    ] {
        let joint = Joint::new(
            Spot::of("top", Side::Bottom).shifted([x, y]),
            Spot::on(Side::Top),
            glue(OAK, 1e-3),
        );
        table.glue(name, leg.clone(), &joint, &library).unwrap();
        let (place, _) = table.place_of(name).unwrap();
        for (got, expected) in place.into_iter().zip([x, y, -0.015 - 1e-3 - 0.35]) {
            assert_close(got, expected, 1e-15);
        }
    }
    let mass = table.mass();
    let inertia = table.inertia();

    // Glued onto a steel plate upside down and turned, it is the same table.
    let plate = Shape::Box {
        size: [2.0, 2.0, 0.01],
    };
    let mut room = Object::new("room", "plate", piece(plate, STEEL));
    let alone = room.mass();
    let joint = Joint::new(
        Spot::of("plate", Side::Top).shifted([0.2, 0.1]),
        Spot::of("top", Side::Top),
        glue(OAK, 1e-3),
    )
    .turned(std::f64::consts::FRAC_PI_2);
    room.glue("table", table.clone(), &joint, &library).unwrap();
    assert_eq!(room.pieces().count(), 6);
    let (leg, _) = room.place_of("table/leg 2").unwrap();
    let layer = 1.2 * 0.8 * 1e-3 * (mass / (0.96 * 0.03 + 4.0 * 0.0025 * 0.701));
    assert_close(room.mass(), alone + mass + layer, 1e-9);
    // The table's x axis now points along y. Being upside down, its y axis
    // points along x.
    for (got, expected) in leg
        .into_iter()
        .zip([0.2 - 0.3, 0.1 + 0.5, 0.005 + 0.001 + 0.03 + 0.351])
    {
        assert_close(got, expected, 1e-12);
    }
    assert!(inertia[2] > inertia[0] && inertia[3].abs() < 1e-12);
}

#[test]
fn impossible_joints_are_refused_and_change_nothing() {
    let library = library();
    let mut object = hammer();
    let before = object.clone();
    let cube = |edge: f64| piece(Shape::Box { size: [edge; 3] }, STEEL);
    let layer = || glue(OAK, 1e-3);
    let on_head = |side| Spot::of("head", side);
    let ball = piece(Shape::Sphere { radius: 0.01 }, STEEL);
    let mut refuse = |name: &str, part: Object, joint: Joint, reason: &str| {
        let error = object.glue(name, part, &joint, &library).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
        assert_eq!(object, before);
    };
    let bottom = || Spot::on(Side::Bottom);
    let top = || on_head(Side::Top);
    refuse(
        "head",
        cube(0.01).into(),
        Joint::new(top(), bottom(), layer()),
        "already has a head",
    );
    refuse(
        "ball",
        ball.into(),
        Joint::new(top(), bottom(), layer()),
        "no flat side",
    );
    refuse(
        "peg",
        cube(0.01).into(),
        Joint::new(Spot::of("handle", Side::Left), bottom(), layer()),
        "no flat side",
    );
    refuse(
        "peg",
        cube(0.01).into(),
        Joint::new(Spot::of("claw", Side::Top), bottom(), layer()),
        "no piece claw",
    );
    refuse(
        "peg",
        cube(0.01).into(),
        Joint::new(Spot::on(Side::Top), bottom(), layer()),
        "name one of them",
    );
    // Half of the cube would hang over the edge of the head.
    refuse(
        "peg",
        cube(0.02).into(),
        Joint::new(top().shifted([0.05, 0.0]), bottom(), layer()),
        "covers the other completely",
    );
    refuse(
        "peg",
        cube(0.01).into(),
        Joint::new(top(), bottom(), glue(OAK, 0.0)),
        "thickness above zero",
    );
    refuse(
        "peg",
        cube(0.01).into(),
        Joint::new(top(), bottom(), glue("epoxy", 1e-3)),
        "epoxy",
    );
    // Glued under the head, this plate would cut through the handle.
    let plate = Shape::Box {
        size: [0.04, 0.03, 0.01],
    };
    refuse(
        "plate",
        piece(plate, STEEL).into(),
        Joint::new(
            on_head(Side::Bottom).shifted([0.02, 0.0]),
            Spot::on(Side::Top),
            layer(),
        ),
        "same space",
    );
}

/// Two balls that meet head on, away from gravity and any floor: one formula
/// gives both speeds.
#[test]
fn two_objects_share_momentum_in_a_hit() {
    let ball = |radius| piece(Shape::Sphere { radius }, STEEL);
    let mut scene = Scene::empty(no_gravity(), library(), Tolerances::default()).unwrap();
    let mut moving = State::at([-0.5, 0.0, 0.0], ROOM);
    moving.velocity = [2.0, 0.0, 0.0];
    let light = scene
        .add(Object::new("light", "ball", ball(0.02)), moving)
        .unwrap();
    let heavy = scene
        .add(
            Object::new("heavy", "ball", ball(0.04)),
            State::at([0.0; 3], ROOM),
        )
        .unwrap();
    scene.advance(1.0).unwrap();
    let hit = &scene.hits()[0];
    assert_eq!(hit.between, ["light", "heavy"]);
    assert_close(hit.time, (0.5 - 0.06) / 2.0, 1e-9);
    assert_close(hit.speed, 2.0, 1e-12);
    assert_eq!(hit.restitution, 0.62);
    // The heavy ball has eight times the mass.
    let shared = 2.0 / 9.0;
    assert_close(
        scene.state_of(light).velocity[0],
        shared - 8.0 / 9.0 * 0.62 * 2.0,
        1e-9,
    );
    assert_close(
        scene.state_of(heavy).velocity[0],
        shared + 1.0 / 9.0 * 0.62 * 2.0,
        1e-9,
    );
    assert_close(scene.energy().unexplained_motion(), 0.0, 1e-12);
}

/// The hammer swings onto a ball that lies on the floor and drives it away.
#[test]
fn a_hammer_drives_a_resting_ball() {
    let mut scene = Scene::empty(on_steel(), library(), Tolerances::default()).unwrap();
    let ball = piece(Shape::Sphere { radius: 0.02 }, STEEL);
    let ball = scene
        .add(
            Object::new("ball", "ball", ball),
            State::at([0.0, 0.0, 0.02], ROOM),
        )
        .unwrap();
    // Head down, aimed so that the head has just cleared the floor when it
    // reaches the ball.
    let below = hammer().place_of("head").unwrap().0[2] + 0.015 - hammer().balance_point()[2];
    let time: f64 = 0.08;
    let mut start = State::at([-0.07 - 3.0 * time, 0.0, 0.005], ROOM);
    start.position[2] += below + 0.5 * G * time * time;
    start.orientation = [0.0, 1.0, 0.0, 0.0];
    start.velocity = [3.0, 0.0, 0.0];
    scene.add(hammer(), start).unwrap();
    for (a, b, value) in [(STEEL, STEEL, 0.7), (STEEL, OAK, 0.4)] {
        scene
            .assume_between(a, b, PairProperty::Restitution, value)
            .unwrap();
    }
    // The ball rests until it is hit.
    scene.advance(0.07).unwrap();
    assert_eq!(scene.state_of(ball).position, [0.0, 0.0, 0.02]);
    scene.advance(0.25).unwrap();
    let hit = scene
        .hits()
        .iter()
        .find(|hit| {
            hit.between.contains(&"ball".to_string()) && !hit.between.contains(&"floor".to_string())
        })
        .expect("the hammer hits the ball");
    assert!(hit.between.contains(&"hammer/head".to_string()), "{hit:?}");
    let speed = scene.state_of(ball).velocity[0];
    assert!(speed > 1.0, "{speed}");
    let energy = scene.energy();
    assert_close(energy.unexplained_motion() / energy.start, 0.0, 1e-3);
}

/// Boxes put on top of each other stay where they are and come to rest, and
/// the upper one falls as soon as its balance point is past the edge.
#[test]
fn a_box_stays_on_another_until_it_hangs_out_too_far() {
    for (overhang, falls) in [(0.098, false), (0.102, true)] {
        let mut scene = Scene::empty(on_steel(), library(), Tolerances::default()).unwrap();
        for (k, name) in ["lower", "upper"].into_iter().enumerate() {
            let size = [0.2, 0.2, 0.1];
            let plate = Object::new(name, "plate", piece(Shape::Box { size }, STEEL));
            let place = [overhang * k as f64, 0.0, 0.05 + 0.1 * k as f64];
            scene.add(plate, State::at(place, ROOM)).unwrap();
        }
        scene.assume(PairProperty::Restitution, 0.6).unwrap();
        scene.advance(3.0).unwrap();
        assert!(scene.is_at_rest());
        let [x, _, z] = scene.state_of(1).position;
        if falls {
            assert!(x > 0.2 && z < 0.12, "upper box at {x}, {z}");
        } else {
            assert_close(x, overhang, 1e-6);
            assert_close(z, 0.15, 1e-6);
        }
        let energy = scene.energy();
        assert_close(energy.unexplained_motion(), 0.0, 1e-4 * energy.start);
    }
}

/// A tall box that falls over one edge without sliding turns height into
/// motion. The solver lifts that edge a little in each step, which must not add
/// energy.
#[test]
fn falling_over_an_edge_adds_no_energy() {
    let object = Object::from(piece(
        Shape::Box {
            size: [0.1, 0.1, 0.4],
        },
        STEEL,
    ));
    let tilt = 0.3_f64;
    let (sin, cos) = tilt.sin_cos();
    let mut start = State::at([0.0, 0.0, 0.05 * sin + 0.2 * cos], ROOM);
    start.orientation = [(0.5 * tilt).cos(), 0.0, (0.5 * tilt).sin(), 0.0];
    let mut scene = Scene::new(object, start, on_steel(), library()).unwrap();
    let height = scene.energy().start;
    // The edge starts to slide at a larger tilt, where friction takes its part.
    for _ in 0..45 {
        scene.advance(0.01).unwrap();
        let energy = scene.energy();
        assert_close(energy.unexplained_motion(), 0.0, 1e-4 * height);
        assert_close(energy.lost_in_contact, 0.0, 1e-3 * height);
    }
    let energy = scene.energy();
    assert!(energy.kinetic > 0.05 * height);
    assert_close(energy.kinetic + energy.potential, height, 1e-3 * height);
}

fn in_air(kelvin: f64, heat_transfer: f64) -> Surroundings {
    Surroundings {
        air: Some(Air {
            temperature_k: kelvin,
            heat_transfer,
        }),
        ..Surroundings::earth()
    }
}

/// The check that ADR 0017 asks for: with glue of the bar's own material, a
/// glued bar gives off heat like the whole bar, within 1 %.
#[test]
fn a_glued_bar_cools_like_the_whole_bar() {
    let size = [0.03, 0.02, 0.3];
    for heat_transfer in [20.0, 5000.0] {
        let objects = [
            Object::from(piece(Shape::Box { size }, STEEL)),
            glued_bar(size, 1e-3),
        ];
        let mut scenes = objects.map(|object| {
            let start = State::at([0.0; 3], 363.15);
            Scene::new(object, start, in_air(ROOM, heat_transfer), library()).unwrap()
        });
        // Until about half of the heat has left.
        let time = if heat_transfer > 100.0 { 5.0 } else { 600.0 };
        for _ in 0..4 {
            for scene in &mut scenes {
                scene.advance(0.25 * time).unwrap();
            }
            let [whole, glued] = scenes.each_ref().map(|scene| scene.energy().heat_to_air);
            assert_close(glued, whole, 0.01 * whole);
            let energy = scenes[1].energy();
            assert_close(energy.unexplained_heat(), 0.0, 1e-6 * whole);
        }
        let [whole, glued] = scenes.each_ref().map(|scene| scene.state().temperature_k);
        assert!((310.0..345.0).contains(&whole), "{whole}");
        assert_close(glued, whole, 0.01 * (363.15 - whole));
    }
}

/// Heat moves between pieces without any air, and none is lost.
#[test]
fn a_hot_head_warms_the_handle() {
    let mut scene = Scene::new(
        hammer(),
        State::at([0.0; 3], ROOM),
        Surroundings::earth(),
        library(),
    )
    .unwrap();
    assert!(scene.set_temperature(0, "nail", 400.0).is_err());
    assert!(scene.set_temperature(0, "head", -1.0).is_err());
    scene.set_temperature(0, "head", 373.15).unwrap();
    let start = scene.state().temperature_k;
    assert!(start > ROOM && start < 373.15);
    let middle = |scene: &Scene, name: &str| {
        let (place, _) = scene.object(0).place_of(name).unwrap();
        scene.temperature_at(place).unwrap()
    };
    assert_close(middle(&scene, "head"), 373.15, 1e-9);
    assert_close(middle(&scene, "handle"), ROOM, 1e-9);
    scene.advance(3600.0).unwrap();
    // An hour takes heat about 2 cm into oak, but not to the middle.
    let head = middle(&scene, "head");
    let near = scene.temperature_at([0.0, 0.0, 0.14]).unwrap();
    assert!(head < 373.0 && near > ROOM + 20.0 && near < head);
    assert_close(middle(&scene, "handle"), ROOM, 0.1);
    assert_close(scene.state().temperature_k, start, 1e-6);
    assert_close(scene.energy().heat_stored, 0.0, 1e-6);
    assert!(scene.set_temperature(0, "head", 300.0).is_err());
    let report = scene.report().to_string();
    assert!(report.contains("heat flow through the glue"));
    assert!(report.contains("thermal_conductivity") || report.contains("thermal conductivity"));
}

/// Two hammers fall onto a box and each other. Wedged objects are the hardest
/// case for the contact solver.
#[test]
fn a_pile_keeps_its_energy_record() {
    let mut scene = Scene::empty(on_steel(), library(), Tolerances::default()).unwrap();
    for (a, b) in [(STEEL, STEEL), (STEEL, OAK), (OAK, OAK)] {
        for (property, value) in [
            (PairProperty::Restitution, 0.6),
            (PairProperty::StaticFriction, 0.5),
            (PairProperty::KineticFriction, 0.4),
        ] {
            scene.assume_between(a, b, property, value).unwrap();
        }
    }
    let size = [0.25, 0.25, 0.1];
    let parts = [
        Object::new("box", "box", piece(Shape::Box { size }, STEEL)),
        named_hammer("lower"),
        named_hammer("upper"),
    ];
    for (k, object) in parts.into_iter().enumerate() {
        let tilt = 1.2 * k as f64;
        let mut start = State::at([0.0, 0.0, 0.05 + 0.3 * k as f64], ROOM);
        start.orientation = [(0.5 * tilt).cos(), (0.5 * tilt).sin(), 0.0, 0.0];
        if k > 0 {
            start.spin = [1.0, 2.0, 0.5];
        }
        scene.add(object, start).unwrap();
    }
    scene.advance(1.5).unwrap();
    let energy = scene.energy();
    assert_close(energy.unexplained_motion(), 0.0, 0.01 * energy.start);
    assert!(energy.kinetic + energy.potential < energy.start);
    let floor = |hit: &physis_blocks::Hit| hit.between.contains(&"floor".to_string());
    assert!(scene.hits().iter().filter(|hit| !floor(hit)).count() >= 10);
    // Nothing sank into the floor.
    for index in 0..3 {
        assert!(scene.state_of(index).position[2] > 0.01);
    }
}

/// An object can start with another one, and knows how low it reaches however
/// it is turned.
#[test]
fn an_object_can_start_with_an_object() {
    let hammer = hammer();
    let pair = Object::new("pair", "tool", hammer.clone());
    let names: Vec<&str> = pair.pieces().map(|(name, _)| name).collect();
    assert_eq!(names, ["tool/handle", "tool/head"]);
    assert_eq!(pair.balance_point(), hammer.balance_point());

    let above_the_middle = hammer.balance_point()[2];
    let upright = hammer.lowest([1.0, 0.0, 0.0, 0.0]);
    assert_close(upright, -0.15 - above_the_middle, 1e-12);
    // On its side, the head reaches lower than the handle: it is 10 cm long.
    let half = std::f64::consts::FRAC_PI_4;
    let lying = [half.cos(), 0.0, half.sin(), 0.0];
    assert_close(hammer.lowest(lying), -0.05, 1e-12);
}
