//! Objects that turn on a hinge.

use physis_blocks::{
    Failure, Floor, Glue, Hinge, Joint, Library, Object, PairProperty, Piece, Scene, Shape, Side,
    Spot, State, Surroundings, Tolerances,
};

const STEEL: &str = "structural_steel";
const CONCRETE: &str = "concrete_c30";
const ROOM: f64 = 293.15;
const G: f64 = 9.806_65;

fn piece(shape: Shape, material: &str) -> Piece {
    Piece::new(shape, material, &Library::builtin().unwrap()).unwrap()
}

fn bar(size: [f64; 3], material: &str) -> Object {
    Object::new("bar", "bar", piece(Shape::Box { size }, material))
}

fn empty() -> Scene {
    let surroundings = Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        ..Surroundings::earth()
    };
    let library = Library::builtin().unwrap();
    let mut scene = Scene::empty(surroundings, library, Tolerances::default()).unwrap();
    for (a, b) in [(STEEL, STEEL), (STEEL, CONCRETE), (CONCRETE, CONCRETE)] {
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

fn across(at: [f64; 3], length: f64) -> Hinge {
    Hinge {
        at,
        axis: [0.0, 1.0, 0.0],
        length,
    }
}

fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// Falling from level, a bar on a hinge at its end passes its lowest point with
/// the speed that the fall of its middle gives, and the hinge then carries 5/2 of
/// its weight.
#[test]
fn a_bar_swings_down_and_up_again() {
    let mut scene = empty();
    let (length, thick) = (1.0, 0.01);
    let bar = bar([length, 0.02, thick], STEEL);
    let weight = bar.mass() * G;
    let index = scene.add(bar, State::at([0.5, 0.0, 2.0], ROOM)).unwrap();
    let pin = [0.0, 0.0, 2.0];
    scene.hinge(index, None, across(pin, 0.04)).unwrap();
    let mut fastest = 0.0_f64;
    let mut highest = 0.0_f64;
    for _ in 0..3_000 {
        scene.advance(1e-3).unwrap();
        let state = scene.state_of(index);
        fastest = fastest.max(state.spin[1].abs());
        if scene.time() > 1.0 {
            highest = highest.max(state.position[2]);
        }
        assert!(distance(scene.world_point(index, [-0.5, 0.0, 0.0]), pin) < 1e-9);
        assert!(state.position[1].abs() < 1e-9);
    }
    // Per mass, with what the thickness adds.
    let inertia = (length * length + thick * thick) / 12.0 + 0.25;
    assert!((fastest / (G / inertia).sqrt() - 1.0).abs() < 1e-5);
    assert!((highest - 2.0).abs() < 1e-3, "{highest}");
    let energy = scene.energy();
    assert!(energy.unexplained_motion().abs() < 1e-4 * weight);
    assert!(energy.lost_in_contact == 0.0 && energy.lost_in_hits == 0.0);
    // The mean over 0.05 s is a little lower than the highest force.
    let hinge = &scene.hinges()[0];
    assert!((2.4..2.501).contains(&(hinge.force / weight)), "{hinge:?}");
    assert_eq!(hinge.between, ["floor", "bar"]);
    let text = scene.report().to_string();
    assert!(text.contains("bar on floor: "), "{text}");
}

/// A toppling chimney bends most at a third of its height, by `m g L / 27` when
/// it is level, and breaks there.
#[test]
fn a_toppling_chimney_breaks_at_a_third_of_its_height() {
    let thick = 0.05;
    let fall = |length: f64| {
        let mut scene = empty();
        let bar = bar([length, thick, thick], CONCRETE);
        let mass = bar.mass();
        let start = State::at([0.5 * length, 0.0, 20.0], ROOM);
        scene.add(bar, start).unwrap();
        scene.hinge(0, None, across([0.0, 0.0, 20.0], 0.1)).unwrap();
        scene.advance(0.12).unwrap();
        let strength = scene.report().values;
        // The library has no value for bending concrete, so that for tension counts.
        let strength = strength.iter().find(|v| v.name == "tensile_strength");
        let strength = strength.expect("it was judged").value;
        let stress = mass * G * length / 27.0 / (thick.powi(3) / 6.0);
        (scene, stress / strength)
    };
    let (whole, expected) = fall(4.5);
    assert!(expected < 0.9 && whole.breaks().is_empty(), "{expected}");
    let load = whole.loads().iter().find(|l| l.failure == Failure::Breaks);
    let share = load.expect("it was judged").share;
    assert!((share / expected - 1.0).abs() < 0.02, "{share} {expected}");

    let (broken, expected) = fall(4.5 * (1.1 / expected).sqrt());
    assert!((expected - 1.1).abs() < 1e-9);
    let first = &broken.breaks()[0];
    assert!(
        (first.load.share / expected - 1.0).abs() < 0.02,
        "{first:?}"
    );
    let length = 4.5 * (1.1 / fall(4.5).1).sqrt();
    let from_hinge = first.at.unwrap()[0] / length + 0.5;
    assert!((from_hinge - 1.0 / 3.0).abs() < 0.01, "{from_hinge}");
}

/// A bar that is longer than its hinge is high hits the floor before the lowest
/// point. To bounce, its end would have to slide back. Friction prevents that if it
/// is above the tangent of the angle to the vertical, and then the bar stops dead.
#[test]
fn a_bar_on_a_hinge_wedges_or_bounces() {
    let (length, high, thick) = (0.6_f64, 0.57, 0.02_f64);
    for (friction, bounces) in [(0.25, true), (0.4, false)] {
        let surroundings = Surroundings {
            floor: Some(Floor::level("alumina_ceramic", 0.0)),
            ..Surroundings::earth()
        };
        let library = Library::builtin().unwrap();
        let mut scene = Scene::empty(surroundings, library, Tolerances::default()).unwrap();
        for (property, value) in [
            (PairProperty::Restitution, 0.4),
            (PairProperty::StaticFriction, friction),
            (PairProperty::KineticFriction, friction),
        ] {
            (scene.assume_between(STEEL, "alumina_ceramic", property, value)).unwrap();
        }
        let bar = bar([length, thick, thick], STEEL);
        let start = State::at([0.5 * length, 0.0, high], ROOM);
        scene.add(bar, start).unwrap();
        scene
            .hinge(0, None, across([0.0, 0.0, high], 0.04))
            .unwrap();
        let mut before = 0.0;
        while scene.hits().is_empty() {
            before = scene.state_of(0).spin[1];
            scene.advance(1e-3).unwrap();
            assert!(scene.time() < 1.0);
        }
        let hit = &scene.hits()[0];
        // From the pin down to the corner that hits.
        let angle = hit.position[0] / high;
        assert!((0.25..0.4).contains(&angle), "{angle}");
        let back = -scene.state_of(0).spin[1] / before;
        if bounces {
            assert!((back - 0.4).abs() < 0.01, "{back}");
            assert_eq!(hit.restitution, 0.4);
        } else {
            assert!(back.abs() < 0.01, "{back}");
            assert_eq!(hit.restitution, 0.0);
        }
        let energy = scene.energy();
        assert!(energy.unexplained_motion().abs() < 1e-4 * energy.start);
    }
}

/// The part next to the hinge stays on it, and the other one falls.
#[test]
fn a_broken_bar_leaves_one_part_on_the_hinge() {
    let mut scene = empty();
    let bar = bar([1.2, 0.04, 0.04], CONCRETE);
    let index = scene.add(bar, State::at([0.6, 0.0, 1.5], ROOM)).unwrap();
    let pin = [0.0, 0.0, 1.5];
    scene.hinge(index, None, across(pin, 0.1)).unwrap();
    let ball = piece(Shape::Sphere { radius: 0.05 }, STEEL);
    let start = State {
        velocity: [0.0, 0.0, -8.0],
        ..State::at([0.9, 0.0, 1.6], ROOM)
    };
    let ball = Object::new("ball", "ball", ball);
    scene.add(ball, start).unwrap();
    scene.advance(0.3).unwrap();
    assert!(!scene.breaks().is_empty());
    let hinges = scene.hinges();
    assert_eq!(hinges.len(), 1);
    assert!(distance(hinges[0].position, pin) < 1e-9, "{hinges:?}");
    let held = (0..scene.count())
        .find(|&k| scene.object(k).name() == hinges[0].between[1])
        .unwrap();
    assert!(distance(scene.state_of(held).position, pin) < 0.7);
    // Everything else has fallen for 0.3 s.
    let lowest = (0..scene.count()).map(|k| scene.state_of(k).position[2]);
    assert!(lowest.fold(f64::INFINITY, f64::min) < 0.9);
    let energy = scene.energy();
    let unexplained = energy.unexplained_motion();
    assert!(unexplained.abs() < 1e-3 * energy.start, "{unexplained}");
}

/// Two bars on one hinge fall on the floor, fold, and come to rest together.
#[test]
fn two_hinged_bars_fall_and_rest() {
    let mut scene = empty();
    let size = [0.3, 0.03, 0.03];
    let one = Object::new("one", "one", piece(Shape::Box { size }, STEEL));
    let two = Object::new("two", "two", piece(Shape::Box { size }, STEEL));
    let (sin, cos) = 0.2_f64.sin_cos();
    let middle = [0.0, 0.0, 0.3];
    // Side by side, 1 mm apart, each with one end at the hinge.
    let lean = |angle: f64| [(0.5 * angle).cos(), 0.0, (0.5 * angle).sin(), 0.0];
    let first = State {
        orientation: lean(0.2),
        ..State::at([-0.15 * cos, -0.0155, 0.3 + 0.15 * sin], ROOM)
    };
    let second = State {
        orientation: lean(-0.2),
        ..State::at([0.15 * cos, 0.0155, 0.3 + 0.15 * sin], ROOM)
    };
    let one = scene.add(one, first).unwrap();
    let two = scene.add(two, second).unwrap();
    scene.hinge(two, Some(one), across(middle, 0.06)).unwrap();
    let together = |scene: &Scene| {
        let ends = [
            scene.world_point(one, [0.15, 0.0155, 0.0]),
            scene.world_point(two, [-0.15, -0.0155, 0.0]),
        ];
        distance(ends[0], ends[1])
    };
    assert!(together(&scene) < 1e-9);
    for _ in 0..30 {
        scene.advance(0.1).unwrap();
        assert!(together(&scene) < 1e-8, "{}", together(&scene));
    }
    assert!(scene.is_at_rest());
    for index in [one, two] {
        assert!((scene.state_of(index).position[2] - 0.015).abs() < 1e-3);
    }
    let energy = scene.energy();
    let unexplained = energy.unexplained_motion();
    assert!(unexplained.abs() < 0.01 * energy.start, "{unexplained}");
}

/// A pendulum keeps swinging and lets a box next to it come to rest.
#[test]
fn a_pendulum_does_not_disturb_what_it_does_not_touch() {
    let mut scene = empty();
    let steel = |size| piece(Shape::Box { size }, STEEL);
    let swinging = Object::new("swinging", "bar", steel([0.3, 0.02, 0.02]));
    let swinging = scene
        .add(swinging, State::at([0.15, 0.0, 1.0], ROOM))
        .unwrap();
    scene
        .hinge(swinging, None, across([0.0, 0.0, 1.0], 0.04))
        .unwrap();
    for (name, height) in [("lower", 0.05), ("upper", 0.151)] {
        let block = Object::new(name, "box", steel([0.1; 3]));
        scene
            .add(block, State::at([2.0, 0.0, height], ROOM))
            .unwrap();
    }
    scene.advance(2.0).unwrap();
    // Objects at rest do not move by a single bit.
    let places = [1, 2].map(|k| scene.state_of(k).position);
    scene.advance(0.5).unwrap();
    assert_eq!(places, [1, 2].map(|k| scene.state_of(k).position));
    assert!(!scene.is_at_rest());
    let energy = scene.energy();
    assert!(energy.unexplained_motion().abs() < 1e-3);
}

/// A door on a post that stands on a heavy plate swings against a stop.
#[test]
fn a_door_bounces_off_its_stop() {
    let library = Library::builtin().unwrap();
    let glue = |base: Spot| {
        let glue = Glue {
            // Acrylic would snap.
            material: STEEL.to_string(),
            thickness: 1e-3,
        };
        Joint::new(base, Spot::on(Side::Bottom), glue)
    };
    let steel = |size| piece(Shape::Box { size }, STEEL);
    let mut frame = Object::new("frame", "plate", steel([2.0, 2.0, 0.3]));
    let middle = Spot::of("plate", Side::Top);
    let post = steel([0.06, 0.06, 0.5]);
    (frame.glue("post", post, &glue(middle.clone()), &library)).unwrap();
    let stop = steel([0.12, 0.12, 0.12]);
    let aside = glue(middle.shifted([0.3, -0.14]));
    (frame.glue("stop", stop, &aside, &library)).unwrap();
    let low = -frame.lowest([1.0, 0.0, 0.0, 0.0]);

    let mut scene = empty();
    let frame = scene.add(frame, State::at([0.0, 0.0, low], ROOM)).unwrap();

    // The door points along y, next to the post, and turns towards x.
    let door = Object::new("door", "door", steel([0.02, 0.3, 0.4]));
    let pin = [0.045, 0.03];
    let middle = [0.062, 0.195, 0.57];
    let speed = 2.0;
    let start = State {
        spin: [0.0, 0.0, -speed],
        velocity: [
            speed * (middle[1] - pin[1]),
            -speed * (middle[0] - pin[0]),
            0.0,
        ],
        ..State::at(middle, ROOM)
    };
    let door = scene.add(door, start).unwrap();
    for up in [0.1, -0.1] {
        let hinge = Hinge {
            at: [pin[0], pin[1], middle[2] + up],
            axis: [0.0, 0.0, 1.0],
            length: 0.05,
        };
        scene.hinge(door, Some(frame), hinge).unwrap();
    }
    let turning = |scene: &Scene| scene.state_of(door).spin[2] - scene.state_of(frame).spin[2];
    while scene.hits().is_empty() {
        scene.advance(0.01).unwrap();
        assert!(scene.time() < 1.5);
        if scene.hits().is_empty() {
            let now = turning(&scene) / -speed;
            assert!(
                (now - 1.0).abs() < 2e-3,
                "{now} at {} s: {:?}",
                scene.time(),
                scene.breaks()
            );
        }
    }
    let hit = scene.hits()[0].clone();
    assert!(
        hit.between == ["frame/stop", "door"] && scene.breaks().is_empty(),
        "{hit:?}"
    );
    assert!(hit.force.is_some());
    // The frame of 9.5 t hardly moves, so the door keeps the part 0.4 of its speed.
    // A light one slides a little, which slows the door further.
    scene.advance(0.3).unwrap();
    let back = turning(&scene) / speed;
    assert!((back - 0.4).abs() < 0.004, "{back}");
    let energy = scene.energy();
    // The solver holds the frame within a few micrometres.
    let height = energy.unexplained_motion() / (G * scene.object(frame).mass());
    assert!(height.abs() < 1e-5, "{height}");
}

#[test]
fn impossible_hinges_are_refused() {
    let mut scene = empty();
    let here = State::at([0.0, 0.0, 1.0], ROOM);
    let bar = scene.add(bar([0.4, 0.02, 0.02], STEEL), here).unwrap();
    let ball = Object::new("ball", "ball", piece(Shape::Sphere { radius: 0.05 }, STEEL));
    let start = State {
        velocity: [1.0, 0.0, 0.0],
        ..State::at([1.0, 0.0, 1.0], ROOM)
    };
    let ball = scene.add(ball, start).unwrap();
    let moving = Object::new("moving", "a", piece(Shape::Box { size: [0.1; 3] }, STEEL));
    let moving = scene
        .add(
            moving,
            State {
                position: [2.0, 0.0, 1.0],
                ..start
            },
        )
        .unwrap();
    let end = [-0.2, 0.0, 1.0];
    let refused = |scene: &mut Scene, index, base, hinge, why: &str| {
        let error = scene.hinge(index, base, hinge).unwrap_err().to_string();
        assert!(error.contains(why), "{error}");
        assert!(scene.hinges().is_empty());
    };
    let good = across(end, 0.04);
    refused(&mut scene, bar, Some(bar), good, "from itself");
    refused(&mut scene, bar, None, across(end, 0.0), "above zero");
    let flat = Hinge {
        axis: [0.0; 3],
        ..good
    };
    refused(&mut scene, bar, None, flat, "a direction");
    refused(&mut scene, bar, Some(moving), good, "farther than");
    refused(
        &mut scene,
        ball,
        None,
        across([1.0, 0.0, 1.0], 0.1),
        "is a ball",
    );
    let there = across([2.0, 0.0, 1.0], 0.1);
    refused(&mut scene, moving, None, there, "move apart at 1.000e0 m/s");
    scene.hinge(bar, None, good).unwrap();
    scene.advance(0.01).unwrap();
    let late = scene.hinge(bar, None, good).unwrap_err();
    assert!(late.to_string().contains("before time moves"));

    let library = Library::builtin().unwrap();
    let mut space = Scene::empty(Surroundings::earth(), library, Tolerances::default()).unwrap();
    let bar = space
        .add(
            piece(
                Shape::Box {
                    size: [0.4, 0.02, 0.02],
                },
                STEEL,
            ),
            here,
        )
        .unwrap();
    refused(&mut space, bar, None, good, "to hold it");
}
