//! Metal bars that bend for good.

use physis_blocks::{
    Air, Bend, Floor, Hinge, Library, Object, PairProperty, Piece, Scene, Shape, State,
    Surroundings, Tolerances,
};

const STEEL: &str = "structural_steel";
const ROOM: f64 = 293.15;

type Vector = [f64; 3];

fn steel(shape: Shape) -> Piece {
    Piece::new(shape, STEEL, &Library::builtin().unwrap()).unwrap()
}

fn block(size: Vector) -> Piece {
    steel(Shape::Box { size })
}

fn ball(radius: f64) -> Object {
    Object::new("ball", "ball", steel(Shape::Sphere { radius }))
}

fn empty(surroundings: Surroundings) -> Scene {
    let library = Library::builtin().unwrap();
    let mut scene = Scene::empty(surroundings, library, Tolerances::default()).unwrap();
    for (property, value) in [
        (PairProperty::Restitution, 0.4),
        (PairProperty::StaticFriction, 0.5),
        (PairProperty::KineticFriction, 0.4),
    ] {
        scene.assume_between(STEEL, STEEL, property, value).unwrap();
    }
    scene
}

/// A steel bar on two blocks, and a steel ball that touches or hits its middle.
/// Along x, or along y if turned.
fn bridge(thick: f64, high: f64, radius: f64, speed: f64, turned: bool) -> Scene {
    let mut scene = empty(Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        ..Surroundings::earth()
    });
    let along = |x: f64, z: f64| if turned { [0.0, x, z] } else { [x, 0.0, z] };
    for (name, x) in [("left", -0.3), ("right", 0.3)] {
        let object = Object::new(name, name, block([0.1, 0.1, high]));
        scene
            .add(object, State::at(along(x, 0.5 * high), ROOM))
            .unwrap();
    }
    let size = if turned {
        [0.02, 0.65, thick]
    } else {
        [0.65, 0.02, thick]
    };
    let bar = Object::new("bar", "bar", block(size));
    scene
        .add(bar, State::at([0.0, 0.0, high + 0.5 * thick], ROOM))
        .unwrap();
    let start = State {
        velocity: [0.0, 0.0, -speed],
        ..State::at([0.0, 0.0, high + thick + radius + 1e-3 * speed], ROOM)
    };
    scene.add(ball(radius), start).unwrap();
    scene
}

/// Sum of all bends so far, in rad.
fn angle(scene: &Scene) -> f64 {
    scene.bends().iter().map(|bend| bend.angle).sum()
}

#[test]
fn a_ball_bends_a_bar_down_in_the_middle() {
    let mut scene = bridge(0.01, 0.1, 0.05, 5.0, false);
    let mass = scene.object(2).mass();
    scene.advance(0.003).unwrap();

    let most = |a: &&Bend, b: &&Bend| a.angle.total_cmp(&b.angle);
    let bend = scene.bends().iter().max_by(most).unwrap();
    assert!(bend.angle > 0.9 * angle(&scene));
    let at = bend.at.unwrap();
    assert!(at[0].abs() < 0.01, "{at:?}");
    let hit = bend.hit.clone().unwrap();
    assert!(hit.contains(&"ball".to_string()) && hit.contains(&"bar".to_string()));

    // The middle went down against the ends, and nothing went sideways.
    let bar = scene.object(2);
    let heights: Vec<f64> = bar.pieces().map(|(name, _)| lowest(bar, name)).collect();
    assert!(heights.len() >= 2);
    let depth = 0.325 * (0.5 * bend.angle).sin();
    let tip = heights.iter().fold(f64::INFINITY, |low, &z| low.min(z));
    assert!(tip < -0.5 * depth, "{tip} {depth}");
    let ball = scene.state_of(3).velocity;
    assert!(ball[1].abs() < 1e-3 && ball[0].abs() < 0.05, "{ball:?}");

    // The bar keeps its mass, number and name, and all energy is accounted for.
    assert_eq!(bar.name(), "bar");
    assert!((bar.mass() / mass - 1.0).abs() < 1e-12);
    assert_eq!(scene.count(), 4);
    let energy = scene.energy();
    let sum: f64 = scene.bends().iter().map(|bend| bend.energy).sum();
    assert!((energy.lost_in_bends / sum - 1.0).abs() < 0.02, "{sum}");
    // The bend needs its angle times the plastic moment.
    let moment = 355.0e6 * 0.02 * 0.01_f64.powi(2) / 4.0;
    assert!((sum / (moment * angle(&scene)) - 1.0).abs() < 0.05, "{sum}");
    assert!(energy.unexplained_motion().abs() < 1e-5 * energy.start);
}

/// Height of the middle of a piece over the balance point of a bar, which here is
/// level on average.
fn lowest(bar: &Object, name: &str) -> f64 {
    let (at, [w, x, y, z]) = bar.place_of(name).unwrap();
    let balance = bar.balance_point();
    let Shape::Box { size } = bar.piece(name).unwrap().shape() else {
        panic!("a bar is a box")
    };
    // Height of an end, seen from the balance point, in the axes of the whole.
    let rise = 2.0 * (x * z - w * y) * 0.5 * size[0];
    let level = at[2] - balance[2];
    (level + rise).min(level - rise)
}

#[test]
fn a_bar_bends_alike_in_all_directions() {
    let bends = |turned: bool| {
        let mut scene = bridge(0.01, 0.1, 0.05, 5.0, turned);
        scene.advance(0.003).unwrap();
        angle(&scene)
    };
    // The order of the contacts differs, and with it the rattling during the hit.
    let (a, b) = (bends(false), bends(true));
    assert!((a / b - 1.0).abs() < 0.1, "{a} {b}");
}

#[test]
fn a_steady_load_bends_only_above_the_plastic_moment() {
    // The gap between the blocks is 50 cm.
    let thick = 0.005;
    let moment = 355.0e6 * 0.02 * thick * thick / 4.0;
    let limit = 4.0 * moment / 0.5 / 9.806_65;
    let density = steel(Shape::Sphere { radius: 1.0 }).mass();
    for (part, bends) in [(0.85, false), (1.4, true)] {
        let radius = f64::cbrt(part * limit / density);
        let mut scene = bridge(thick, 0.2, radius, 0.0, false);
        for _ in 0..30 {
            scene.advance(0.01).unwrap();
        }
        assert_eq!(!scene.bends().is_empty(), bends, "{part}");
        assert!(scene.breaks().is_empty());
        let sinks = 0.2 + thick + radius - scene.state_of(3).position[2];
        if bends {
            assert!(scene.bends()[0].hit.is_none());
            assert!(sinks > 0.015, "{sinks}");
        } else {
            assert!(sinks.abs() < 1e-6, "{sinks}");
            assert!(scene.hits().is_empty());
        }
        // The heavy ball on the light bar gains no energy by itself.
        let energy = scene.energy();
        assert!(energy.unexplained_motion().abs() < 2e-4 * energy.start);
    }
}

/// Momentum of all objects, and that about the origin.
fn momenta(scene: &Scene) -> [Vector; 2] {
    let mut all = [[0.0; 3]; 2];
    for index in 0..scene.count() {
        let (object, state) = (scene.object(index), scene.state_of(index));
        let push = state.velocity.map(|v| object.mass() * v);
        let [w, x, y, z] = state.orientation;
        // Columns of the turn.
        let turn = [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y + w * z),
                2.0 * (x * z - w * y),
            ],
            [
                2.0 * (x * y - w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z + w * x),
            ],
            [
                2.0 * (x * z + w * y),
                2.0 * (y * z - w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ];
        let own = turn.map(|axis| (0..3).map(|k| axis[k] * state.spin[k]).sum::<f64>());
        let [xx, yy, zz, xy, xz, yz] = object.inertia();
        let own = [
            xx * own[0] + xy * own[1] + xz * own[2],
            xy * own[0] + yy * own[1] + yz * own[2],
            xz * own[0] + yz * own[1] + zz * own[2],
        ];
        let p = state.position;
        let orbit = [
            p[1] * push[2] - p[2] * push[1],
            p[2] * push[0] - p[0] * push[2],
            p[0] * push[1] - p[1] * push[0],
        ];
        for k in 0..3 {
            all[0][k] += push[k];
            all[1][k] += orbit[k] + (0..3).map(|j| turn[j][k] * own[j]).sum::<f64>();
        }
    }
    all
}

#[test]
fn a_hit_in_empty_space_keeps_all_momentum() {
    let mut scene = empty(Surroundings {
        gravity: [0.0; 3],
        floor: None,
        air: None,
    });
    let bar = Object::new("bar", "bar", block([1.0, 0.02, 0.01]));
    let start = State {
        spin: [3.0, 0.0, 1.0],
        ..State::at([0.0; 3], ROOM)
    };
    scene.add(bar, start).unwrap();
    let start = State {
        velocity: [0.0, 0.0, -30.0],
        ..State::at([0.1, 0.0, 0.06], ROOM)
    };
    scene.add(ball(0.05), start).unwrap();
    let before = momenta(&scene);
    scene.advance(0.0005).unwrap();
    assert!(!scene.bends().is_empty());
    let after = momenta(&scene);
    for k in 0..3 {
        assert!(
            (before[0][k] - after[0][k]).abs() < 1e-9,
            "{before:?} {after:?}"
        );
        assert!(
            (before[1][k] - after[1][k]).abs() < 1e-9,
            "{before:?} {after:?}"
        );
    }
    let energy = scene.energy();
    assert!(energy.unexplained_motion().abs() < 1e-6 * energy.start);
}

/// A hot bar cools on in the air after it bent, and no heat gets lost.
#[test]
fn a_bent_bar_keeps_its_heat() {
    let surroundings = Surroundings {
        air: Some(Air {
            temperature_k: ROOM,
            heat_transfer: 20.0,
        }),
        gravity: [0.0; 3],
        floor: None,
    };
    let mut scene = empty(surroundings);
    let bar = Object::new("bar", "bar", block([0.6, 0.02, 0.01]));
    scene.add(bar, State::at([0.0; 3], ROOM + 9.0)).unwrap();
    let start = State {
        velocity: [0.0, 0.0, -30.0],
        ..State::at([0.0, 0.0, 0.06], ROOM)
    };
    scene.add(ball(0.05), start).unwrap();
    scene.advance(0.0005).unwrap();
    assert!(!scene.bends().is_empty());
    let before = scene.state_of(0).temperature_k;
    assert!((before - ROOM - 9.0).abs() < 1e-3, "{before}");
    scene.advance(30.0).unwrap();
    let after = scene.state_of(0).temperature_k;
    // As a thin bar that is equally warm inside: exp(-h A t / C).
    let bar = scene.object(0);
    let area = 2.0 * (0.6 * 0.02 + 0.6 * 0.01 + 0.02 * 0.01);
    let fade = f64::exp(-20.0 * area * 30.0 / (bar.mass() * 490.0));
    assert!((after - ROOM - 9.0 * fade).abs() < 0.03, "{after}");
    let energy = scene.energy();
    assert!(energy.unexplained_heat().abs() < 1e-6 * energy.heat_to_air.abs());
}

#[test]
fn a_bent_bar_stays_on_its_hinge() {
    let mut scene = empty(Surroundings {
        floor: Some(Floor::level(STEEL, -2.0)),
        ..Surroundings::earth()
    });
    let bar = Object::new("bar", "bar", block([0.6, 0.02, 0.01]));
    scene.add(bar, State::at([0.0; 3], ROOM)).unwrap();
    let pin = Hinge {
        at: [-0.3, 0.0, 0.0],
        axis: [0.0, 1.0, 0.0],
        length: 0.02,
    };
    scene.hinge(0, None, pin).unwrap();
    let start = State {
        velocity: [0.0, 0.0, 15.0],
        ..State::at([0.0, 0.0, -0.06], ROOM)
    };
    scene.add(ball(0.05), start).unwrap();
    scene.advance(0.001).unwrap();
    assert!(!scene.bends().is_empty());
    for _ in 0..20 {
        scene.advance(0.005).unwrap();
    }
    // The end at the hinge is still there.
    let bar = scene.object(0);
    let (at, [w, x, y, z]) = bar.place_of("bar-a").unwrap();
    let Shape::Box { size } = bar.piece("bar-a").unwrap().shape() else {
        panic!("a bar is a box")
    };
    let along = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
    ];
    let end = [0, 1, 2].map(|k| at[k] - 0.5 * size[0] * along[k]);
    let end = scene.world_point(0, end);
    let away = f64::hypot(end[0] + 0.3, end[1]).hypot(end[2]);
    assert!(away < 1e-6, "{end:?}");
    let energy = scene.energy();
    let moving = 0.5 * scene.object(1).mass() * 15.0_f64.powi(2);
    assert!(energy.unexplained_motion().abs() < 1e-4 * moving);
}
