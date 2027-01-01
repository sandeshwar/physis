//! Things that break, against textbook formulas and conservation laws.

use physis_blocks::{
    Air, Effect, Failure, Floor, Glue, Joint, Library, Object, PairProperty, Piece, Scene, Shape,
    Side, Spot, State, Surroundings, Tolerances, Treatment,
};

const STEEL: &str = "structural_steel";
const OAK: &str = "oak_along_grain";
const CONCRETE: &str = "concrete_c30";
const GLASS: &str = "soda_lime_glass";
const ACRYLIC: &str = "pmma";
const ROOM: f64 = 293.15;
const GRAVITY: f64 = 9.806_65;

fn library() -> Library {
    Library::builtin().unwrap()
}

fn block(size: [f64; 3], material: &str) -> Piece {
    Piece::new(Shape::Box { size }, material, &library()).unwrap()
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
    Scene::empty(surroundings, library(), Tolerances::default()).unwrap()
}

/// Bounce and friction for everything that the library leaves open.
fn assume_contacts(scene: &mut Scene) {
    let materials = [STEEL, OAK, CONCRETE, GLASS, ACRYLIC];
    for (k, a) in materials.iter().enumerate() {
        for b in &materials[k..] {
            for (property, value) in [
                (PairProperty::Restitution, 0.4),
                (PairProperty::StaticFriction, 0.5),
                (PairProperty::KineticFriction, 0.4),
            ] {
                scene.assume_between(a, b, property, value).unwrap();
            }
        }
    }
}

fn assert_close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance * expected.abs(),
        "{got} should be {expected}"
    );
}

/// Half the distance between the legs, and half the width of the post that
/// carries the weight, in m.
const ARM: f64 = 0.25;
const POST: f64 = 0.005;
/// Length, width and height of the deck.
const DECK: [f64; 3] = [0.6, 0.03, 0.02];

/// A concrete deck with a steel weight on a post in its middle, all in one
/// object. The two legs are 1 mm wide, so that it is clear where they push.
fn bridge(weight_height: f64) -> Object {
    let mut bridge = Object::new("bridge", "deck", block(DECK, CONCRETE));
    let library = library();
    for (name, x) in [("left", -ARM), ("right", ARM)] {
        let spot = Spot::of("deck", Side::Bottom).shifted([x, 0.0]);
        let leg = block([0.001, 0.03, 0.05], GLASS);
        bridge
            .glue(name, leg, &joint(spot, Side::Top, ACRYLIC), &library)
            .unwrap();
    }
    let post = block([2.0 * POST, 0.03, 0.03], STEEL);
    let spot = Spot::of("deck", Side::Top);
    bridge
        .glue("post", post, &joint(spot, Side::Bottom, ACRYLIC), &library)
        .unwrap();
    let weight = block([0.1, 0.1, weight_height], STEEL);
    let spot = Spot::of("post", Side::Top);
    bridge
        .glue(
            "weight",
            weight,
            &joint(spot, Side::Bottom, ACRYLIC),
            &library,
        )
        .unwrap();
    bridge
}

/// Bending moment beside the post, from the balance of the part to its left:
/// the push of the leg on the deck times its arm, less the deck's own weight.
fn moment(bridge: &Object) -> f64 {
    let mass = |name| bridge.piece(name).unwrap().mass();
    let deck = mass("deck") * GRAVITY / DECK[0];
    let push = 0.5 * bridge.mass() * GRAVITY - mass("left") * GRAVITY;
    let overhang = 0.5 * DECK[0] - POST;
    push * (ARM - POST) - 0.5 * deck * overhang * overhang
}

/// Bending: the deck fails where the moment reaches the strength times
/// `w h² / 6`, and it fails beside the post.
#[test]
fn a_loaded_bar_breaks_at_the_textbook_load() {
    let limit = 2.9e6 * DECK[1] * DECK[2] * DECK[2] / 6.0;
    // The moment grows evenly with the height of the weight.
    let [low, high] = [0.03, 0.07].map(|height| moment(&bridge(height)));
    let height = 0.03 + 0.04 * (limit - low) / (high - low);
    assert_close(moment(&bridge(height)), limit, 1e-9);
    for (part, breaks) in [(0.98, false), (1.02, true)] {
        let bridge = bridge(height * part);
        let share = moment(&bridge) / limit;
        let mut scene = empty(on_steel());
        assume_contacts(&mut scene);
        // Feet that slide freely. Otherwise friction could hold the legs like
        // those of an arch, by an amount that nothing determines.
        for property in [PairProperty::StaticFriction, PairProperty::KineticFriction] {
            scene.assume_between(GLASS, STEEL, property, 0.0).unwrap();
        }
        let start = State::at([0.0, 0.0, 0.05 + 1e-4 + 0.5 * DECK[2]], ROOM);
        let start = State {
            position: {
                let balance = bridge.balance_point();
                let mut position = start.position;
                position[2] += balance[2];
                position
            },
            ..start
        };
        scene.add(bridge, start).unwrap();
        until_a_break(&mut scene, 0.2);
        let load = if breaks {
            scene.breaks()[0].load.clone()
        } else {
            assert!(scene.breaks().is_empty() && scene.is_at_rest());
            let deck = |load: &&physis_blocks::Load| {
                load.of == "bridge/deck" && load.failure == Failure::Breaks
            };
            scene.loads().iter().find(deck).unwrap().clone()
        };
        assert_close(load.share, share, 5e-3);
        if breaks {
            let first = &scene.breaks()[0];
            assert_eq!((load.of.as_str(), &first.hit), ("bridge/deck", &None));
            assert_close(first.at.unwrap()[0].abs(), POST, 1e-6);
            assert!(scene.count() >= 2);
        }
    }
}

/// A bar in two halves, glued end to end.
fn halves(material: &str) -> Object {
    let half = [0.3, 0.02, 0.02];
    let mut bar = Object::new("bar", "left", block(half, OAK));
    let glue = joint(Spot::on(Side::Right), Side::Left, material);
    bar.glue("right", block(half, OAK), &glue, &library())
        .unwrap();
    bar
}

/// A bar that falls level onto the narrow top of a steel wedge.
fn fall(bar: Object, height: f64) -> Scene {
    let mut scene = empty(on_steel());
    assume_contacts(&mut scene);
    let anvil = Object::new("anvil", "anvil", block([0.02, 0.1, 0.1], STEEL));
    scene.add(anvil, State::at([0.0, 0.0, 0.05], ROOM)).unwrap();
    scene
        .add(bar, State::at([0.0, 0.0, 0.11 + height], ROOM))
        .unwrap();
    scene
}

/// Energy in J/m² of a crack across the grain. The library has none for oak;
/// this is teak (Jeronimidis, The fracture of wood in relation to its structure,
/// 1976, Table 2: twice the 9000 J/m² for each of the two surfaces).
const ACROSS_GRAIN: f64 = 1.8e4;

/// The weaker of glue and wood gives way. Welded with steel, the wood breaks;
/// with a weak glue, the joint does.
#[test]
fn the_weaker_of_glue_and_wood_gives_way() {
    for (glue, height, expected) in [
        (ACRYLIC, 4.0, "bar: glue between left and right"),
        (STEEL, 12.0, "bar/"),
    ] {
        let mut scene = fall(halves(glue), height);
        scene
            .assume_of(OAK, "fracture_energy", ACROSS_GRAIN)
            .unwrap();
        let lands = (2.0 * height / GRAVITY).sqrt();
        scene.advance(lands - 0.01).unwrap();
        until_a_break(&mut scene, 0.05);
        let first = scene
            .breaks()
            .first()
            .unwrap_or_else(|| panic!("{glue}: {}", scene.report()));
        assert!(first.load.of.starts_with(expected), "{glue}: {first:?}");
        assert_eq!(first.hit, Some(["anvil".to_string(), hit_name(first)]));
    }
}

/// The piece that touched the anvil, as named in the hit.
fn hit_name(first: &physis_blocks::Break) -> String {
    first.hit.as_ref().unwrap()[1].clone()
}

/// Go on in short steps until something breaks.
fn until_a_break(scene: &mut Scene, seconds: f64) {
    let end = scene.time() + seconds;
    while scene.breaks().is_empty() && scene.time() < end {
        scene.advance(1e-3).unwrap();
    }
}

#[test]
fn a_gentle_fall_breaks_nothing() {
    let bar = Object::new("bar", "bar", block([0.6, 0.02, 0.02], OAK));
    let mut scene = fall(bar, 0.05);
    scene.advance(0.5).unwrap();
    assert!(scene.breaks().is_empty(), "{}", scene.report());
    let load = scene.loads().iter().find(|load| load.of == "bar").unwrap();
    assert!(load.share > 0.05 && load.share < 1.0, "{load:?}");
}

#[test]
fn a_hard_fall_breaks_a_bar_into_sound_parts() {
    let whole = || Object::new("bar", "bar", block([0.6, 0.02, 0.02], CONCRETE));
    let mut hard = fall(whole(), 0.02);
    hard.advance(0.3).unwrap();
    let first = &hard.breaks()[0];
    assert_eq!(first.into, ["bar".to_string(), "bar/bar-b".to_string()]);
    assert!(first.load.share > 1.0 && first.energy_lost >= 0.0);
    assert!(first.load.range[0] < first.load.share && first.load.share < first.load.range[1]);
    let energy = hard.energy();
    let unexplained = energy.unexplained_motion() / energy.start;
    assert!(unexplained.abs() < 1e-3, "{unexplained}");
    // The parts weigh what the bar did, and none lies inside the floor.
    let mass: f64 = (1..hard.count()).map(|k| hard.object(k).mass()).sum();
    assert_close(mass, whole().mass(), 1e-12);
    for k in 1..hard.count() {
        assert!(hard.state_of(k).position[2] > 0.009);
    }
}

/// A crack through this bar needs 100 J/m² times 4 cm², 0.04 J, whatever the
/// force of the hit. The bar brings `m g h`.
#[test]
fn a_hit_must_pay_for_the_crack() {
    let needs = 100.0 * 0.02 * 0.02;
    let bar = || Object::new("bar", "bar", block([0.6, 0.02, 0.02], CONCRETE));
    let weight = bar().mass() * GRAVITY;
    let drop = |height: f64| {
        let mut scene = fall(bar(), height);
        scene
            .advance((2.0 * height / GRAVITY).sqrt() + 0.02)
            .unwrap();
        scene
    };
    // Far above its strength, but with too little energy.
    let scene = drop(0.9 * needs / weight);
    assert!(scene.breaks().is_empty(), "{}", scene.report());
    let load = scene.loads().iter().find(|load| load.of == "bar").unwrap();
    assert!(load.share > 2.0, "{load:?}");
    assert!(load.cracked > 0.1 && load.cracked < 0.9, "{load:?}");
    let text = scene.report().to_string();
    assert!(text.contains("of the energy for a crack"), "{text}");
    assert!(text.contains("concrete_c30 fracture_energy: 100 ± 30 J/m^2"));

    let scene = drop(4.0 * needs / weight);
    assert!(!scene.breaks().is_empty(), "{}", scene.report());
    for broken in scene.breaks() {
        assert_close(broken.crack_energy.unwrap(), needs, 1e-9);
        assert!(broken.energy_lost >= needs * (1.0 - 1e-9), "{broken:?}");
    }
    let energy = scene.energy();
    assert!(energy.unexplained_motion().abs() < 1e-3 * energy.start);
}

/// The library has no crack energy for oak across the grain. Then only its
/// strength counts, the report says so, and an assumed value fills the gap.
#[test]
fn a_missing_crack_energy_is_reported_and_can_be_assumed() {
    let bar = || Object::new("bar", "bar", block([0.6, 0.02, 0.02], OAK));
    let missing = |scene: &Scene| {
        let named =
            |effect: &&Effect| effect.of == "bar" && effect.name == "energy that a crack needs";
        let report = scene.report();
        let effect = report.effects.iter().find(named).unwrap();
        matches!(&effect.treatment, Treatment::NotAvailable(why) if why.contains("oak_along_grain has no fracture_toughness"))
    };
    let mut scene = fall(bar(), 4.0);
    until_a_break(&mut scene, 0.92);
    assert!(missing(&scene));
    assert_eq!(scene.breaks()[0].crack_energy, None);

    // Tough wood takes the same fall: a crack needs more than the bar brings.
    let mut scene = fall(bar(), 4.0);
    scene
        .assume_of(OAK, "fracture_energy", ACROSS_GRAIN)
        .unwrap();
    until_a_break(&mut scene, 0.92);
    assert!(scene.breaks().is_empty() && !missing(&scene));
    assert!(ACROSS_GRAIN * 0.02 * 0.02 > bar().mass() * GRAVITY * 4.0);
    let text = scene.report().to_string();
    assert!(text.contains("fracture_energy: 18000 J/m^2 (ASSUMED)"));
}

/// Momentum, spin about the origin and energy of all objects.
fn totals(scene: &Scene) -> ([f64; 3], [f64; 3]) {
    let (mut momentum, mut turning) = ([0.0; 3], [0.0; 3]);
    for index in 0..scene.count() {
        let (state, object) = (scene.state_of(index), scene.object(index));
        let mass = object.mass();
        let push = state.velocity.map(|v| mass * v);
        let [x, y, z] = state.position;
        let own = turned_inertia(object.inertia(), state.orientation, state.spin);
        let arm = [
            y * push[2] - z * push[1],
            z * push[0] - x * push[2],
            x * push[1] - y * push[0],
        ];
        for k in 0..3 {
            momentum[k] += push[k];
            turning[k] += arm[k] + own[k];
        }
    }
    (momentum, turning)
}

fn rotate([w, x, y, z]: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let axis = [x, y, z];
    let once = cross(axis, v);
    let twice = cross(axis, once);
    std::array::from_fn(|k| v[k] + 2.0 * (w * once[k] + twice[k]))
}

fn turned_inertia(inertia: [f64; 6], turn: [f64; 4], spin: [f64; 3]) -> [f64; 3] {
    let [w, x, y, z] = turn;
    let own = rotate([w, -x, -y, -z], spin);
    let [xx, yy, zz, xy, xz, yz] = inertia;
    rotate(
        turn,
        [
            xx * own[0] + xy * own[1] + xz * own[2],
            xy * own[0] + yy * own[1] + yz * own[2],
            xz * own[0] + yz * own[1] + zz * own[2],
        ],
    )
}

/// A ball breaks a turning glued bar in flight. Nothing outside acts, so the
/// parts together keep the momentum and the turning of the start.
#[test]
fn breaking_in_flight_keeps_momentum() {
    let mut scene = empty(Surroundings {
        gravity: [0.0; 3],
        ..Surroundings::earth()
    });
    assume_contacts(&mut scene);
    let mut bar = halves(ACRYLIC);
    let tip = block([0.05, 0.05, 0.05], STEEL);
    let spot = Spot::of("right", Side::Right);
    let end = joint(spot, Side::Left, ACRYLIC);
    bar.glue("tip", tip, &end, &library()).unwrap();
    let mut start = State::at([0.0; 3], ROOM);
    start.spin = [0.3, 0.2, 1.0];
    scene.add(bar, start).unwrap();
    let ball = Piece::new(Shape::Sphere { radius: 0.03 }, STEEL, &library()).unwrap();
    let mut start = State::at([-0.2, 0.004, 0.15], ROOM);
    start.velocity = [0.0, 0.0, -12.0];
    scene.add(Object::new("ball", "ball", ball), start).unwrap();
    let (momentum, turning) = totals(&scene);
    scene.advance(0.05).unwrap();
    assert!(!scene.breaks().is_empty(), "{}", scene.report());
    let (now, turned) = totals(&scene);
    for k in 0..3 {
        assert!((now[k] - momentum[k]).abs() < 1e-9, "{now:?} {momentum:?}");
        assert!(
            (turned[k] - turning[k]).abs() < 2e-4,
            "{turned:?} {turning:?}"
        );
    }
    let energy = scene.energy();
    let cracks: f64 = scene.breaks().iter().filter_map(|b| b.crack_energy).sum();
    assert!(cracks > 0.0 && energy.lost_in_breaks >= cracks);
    assert!((energy.unexplained_motion() / energy.start).abs() < 1e-6);
}

/// The parts of a warm bar stay as warm as they were, and no heat gets lost.
#[test]
fn a_broken_bar_keeps_its_heat() {
    let library = library();
    for cooling in [false, true] {
        // The glue must stay in the range for which its strength is known.
        let warm = 300.0;
        let mut scene = empty(Surroundings {
            air: cooling.then_some(Air {
                temperature_k: 290.0,
                heat_transfer: 40.0,
            }),
            ..on_steel()
        });
        assume_contacts(&mut scene);
        // So that only the glue gives way.
        scene
            .assume_of(OAK, "fracture_energy", ACROSS_GRAIN)
            .unwrap();
        let anvil = Object::new("anvil", "anvil", block([0.02, 0.1, 0.1], STEEL));
        scene.add(anvil, State::at([0.0, 0.0, 0.05], ROOM)).unwrap();
        let bar = halves(ACRYLIC);
        let capacity: f64 = bar
            .pieces()
            .map(|(_, piece)| {
                piece.mass() * piece.material().require("specific_heat").unwrap().value
            })
            .sum();
        let bar = scene.add(bar, State::at([0.0, 0.0, 4.11], ROOM)).unwrap();
        scene.set_temperature(bar, "left", warm).unwrap();
        let _ = &library;
        // Just before it lands.
        scene.advance(0.9).unwrap();
        assert!(scene.breaks().is_empty());
        let before = (scene.energy(), scene.temperature_in(bar, [0.0; 3]).unwrap());
        scene.advance(0.004).unwrap();
        assert!(!scene.breaks().is_empty(), "{}", scene.report());
        let energy = scene.energy();
        let moved = (energy.heat_stored - before.0.heat_stored).abs();
        assert!(moved < 0.01 * capacity, "{moved} J of {capacity} J/K");
        assert!(energy.unexplained_heat().abs() < 1e-6 * capacity);
        let first = scene.object(bar).pieces().next().unwrap().0.to_string();
        assert!(first.starts_with("left"), "{first}");
        let now = scene.temperature_in(bar, [0.0; 3]).unwrap();
        assert!((now - before.1).abs() < 0.05, "{now} {before:?}");
        // Later on, the heat that left is still the heat that arrived.
        scene.advance(20.0).unwrap();
        let energy = scene.energy();
        assert!(energy.unexplained_heat().abs() < 1e-6 * capacity);
        assert_eq!(energy.heat_to_air > 0.1 * capacity, cooling);
    }
}

/// Glass has no strength in the library, so the report says that it cannot
/// tell. An assumed value fills the gap.
#[test]
fn a_missing_strength_is_reported_and_can_be_assumed() {
    let pane = || Object::new("bar", "bar", block([0.4, 0.03, 0.006], GLASS));
    let missing = |scene: &Scene| {
        let named = |effect: &&Effect| effect.of == "bar" && effect.name == "breaking of pieces";
        let report = scene.report();
        let effect = report.effects.iter().find(named).unwrap();
        matches!(&effect.treatment, Treatment::NotAvailable(why) if why.contains("tensile_strength"))
    };
    let mut scene = fall(pane(), 1.0);
    scene.advance(0.6).unwrap();
    assert!(scene.breaks().is_empty() && missing(&scene));

    let mut scene = fall(pane(), 1.0);
    scene.assume_of(GLASS, "tensile_strength", 4e7).unwrap();
    until_a_break(&mut scene, 0.6);
    assert!(!scene.breaks().is_empty() && !missing(&scene));
    let text = scene.report().to_string();
    assert!(
        text.contains("tensile_strength: 40000000 Pa (ASSUMED)"),
        "{text}"
    );
    assert!(
        scene
            .assume_of("unobtainium", "tensile_strength", 1.0)
            .is_err()
    );
}
