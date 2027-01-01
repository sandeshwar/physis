//! Building blocks from `.phys` files.

use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

use physis_blocks::language::{Module, explain};
use physis_blocks::{
    Air, Floor, Glue, Hinge, Joint, Library, Object, PairProperty, Piece, Scene, Shape, Side, Spot,
    State, Surroundings, Tolerances,
};

const STEEL: &str = "structural_steel";
const OAK: &str = "oak_along_grain";
const CERAMIC: &str = "alumina_ceramic";
const CONCRETE: &str = "concrete_c30";

fn example(name: &str) -> Module {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/blocks");
    let path = folder.join(name);
    let source = fs::read_to_string(&path).unwrap();
    Module::new(&path, &source, Library::builtin().unwrap()).unwrap()
}

fn module(source: &str) -> Module {
    Module::new("test.phys".as_ref(), source, Library::builtin().unwrap()).unwrap()
}

// Units, multiplied in the same way as in a file.
fn cm(x: f64) -> f64 {
    x * 1e-2
}
fn mm(x: f64) -> f64 {
    x * 1e-3
}
fn deg(x: f64) -> f64 {
    x * (PI / 180.0)
}

fn piece(shape: Shape, material: &str) -> Piece {
    Piece::new(shape, material, &Library::builtin().unwrap()).unwrap()
}

fn glue(material: &str, thickness: f64) -> Glue {
    Glue {
        material: material.to_string(),
        thickness,
    }
}

/// The hammer of the Rust example.
fn hammer() -> Object {
    let handle = Shape::Cylinder {
        radius: cm(1.5),
        height: cm(30.0),
    };
    let head = Shape::Box {
        size: [cm(10.0), cm(3.0), cm(3.0)],
    };
    let mut hammer = Object::new("hammer", "handle", piece(handle, OAK));
    let joint = Joint::new(
        Spot::on(Side::Top),
        Spot::on(Side::Bottom),
        glue("pmma", mm(0.2)),
    );
    let library = Library::builtin().unwrap();
    (hammer.glue("head", piece(head, STEEL), &joint, &library)).unwrap();
    hammer
}

fn table() -> Object {
    let (length, width, height, thickness, leg) = (cm(120.0), cm(70.0), cm(75.0), cm(3.0), cm(5.0));
    let layer = mm(0.2);
    let x = length / 2.0 - leg / 2.0 - cm(2.5);
    let y = width / 2.0 - leg / 2.0 - cm(2.5);
    let long = height - thickness - layer;
    let top = Shape::Box {
        size: [length, width, thickness],
    };
    let mut table = Object::new("table", "top", piece(top, OAK));
    for (name, at) in [
        ("leg1", [x, y]),
        ("leg2", [x, -y]),
        ("leg3", [-x, y]),
        ("leg4", [-x, -y]),
    ] {
        let joint = Joint::new(
            Spot::of("top", Side::Bottom).shifted(at),
            Spot::on(Side::Top),
            glue("pmma", layer),
        );
        let leg = Shape::Box {
            size: [leg, leg, long],
        };
        (table.glue(name, piece(leg, OAK), &joint, &Library::builtin().unwrap())).unwrap();
    }
    table
}

fn cup() -> Object {
    let (radius, height, wall) = (cm(4.0), cm(8.0), mm(5.0));
    let library = Library::builtin().unwrap();
    let joint = |base: Spot, part: Side| Joint::new(base, Spot::on(part), glue(CERAMIC, mm(0.1)));
    let base = Shape::Cylinder {
        radius,
        height: 1.5 * wall,
    };
    let mut cup = Object::new("cup", "base", piece(base, CERAMIC));
    let side = Shape::Tube {
        radius,
        height,
        wall,
    };
    let bar = |x: f64, z: f64| Shape::Box {
        size: [x, cm(1.0), z],
    };
    let on_rim = Spot::of("side", Side::Top).shifted([radius - wall / 2.0, 0.0]);
    let under_arm = Spot::of("arm", Side::Bottom).shifted([mm(6.0), 0.0]);
    for (name, shape, joint) in [
        (
            "side",
            side,
            joint(Spot::of("base", Side::Top), Side::Bottom),
        ),
        (
            "foot",
            bar(0.8 * wall, mm(8.0)),
            joint(on_rim, Side::Bottom),
        ),
        (
            "arm",
            bar(cm(2.0), mm(8.0)),
            joint(Spot::of("foot", Side::Right), Side::Left),
        ),
        (
            "grip",
            bar(mm(8.0), 0.6 * height),
            joint(under_arm, Side::Top),
        ),
    ] {
        cup.glue(name, piece(shape, CERAMIC), &joint, &library)
            .unwrap();
    }
    cup
}

/// Everything that both runs can tell must be the same, to the last digit.
fn assert_same(mut file: Scene, mut rust: Scene, seconds: f64) -> Scene {
    std::thread::scope(|scope| {
        scope.spawn(|| rust.advance(seconds).unwrap());
        file.advance(seconds).unwrap();
    });
    assert_eq!(file.count(), rust.count());
    for index in 0..file.count() {
        assert_eq!(file.object(index), rust.object(index));
        assert_eq!(file.state_of(index), rust.state_of(index));
    }
    assert_eq!(file.report(), rust.report());
    file
}

#[test]
fn a_hammer_from_a_file_falls_like_the_one_in_rust() {
    let surroundings = Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        air: Some(Air {
            temperature_k: 293.15,
            heat_transfer: 10.0,
        }),
        ..Surroundings::earth()
    };
    let library = Library::builtin().unwrap();
    let mut scene = Scene::empty(surroundings, library, Tolerances::default()).unwrap();
    let block = Shape::Box {
        size: [cm(12.0), cm(12.0), cm(8.0)],
    };
    let block = Object::new("block", "block", piece(block, STEEL));
    let start = State::at([0.0, 0.0, cm(8.0) / 2.0], 293.15);
    scene.add(block, start).unwrap();
    let mut start = State::at([cm(-2.0), cm(1.0), cm(50.0)], 293.15);
    let (sin, cos) = (0.5 * deg(90.0)).sin_cos();
    start.orientation = [cos, 0.0, sin, 0.0];
    start.spin = [0.0, 1.0, 0.0];
    let index = scene.add(hammer(), start).unwrap();
    scene.set_temperature(index, "head", 333.15).unwrap();
    for (a, b, property, value) in [
        (STEEL, STEEL, PairProperty::Restitution, 0.6),
        (STEEL, OAK, PairProperty::Restitution, 0.5),
        (STEEL, OAK, PairProperty::KineticFriction, 0.4),
    ] {
        scene.assume_between(a, b, property, value).unwrap();
    }

    let run = example("hammer.phys").scene("Drop").unwrap();
    assert_eq!(run.duration, 5.0);
    assert_same(run.scene, scene, run.duration);
}

#[test]
fn a_cup_from_a_file_slides_off_the_table_like_the_one_in_rust() {
    let surroundings = Surroundings {
        floor: Some(Floor::level(CONCRETE, 0.0)),
        ..Surroundings::earth()
    };
    let library = Library::builtin().unwrap();
    let mut scene = Scene::empty(surroundings, library, Tolerances::default()).unwrap();
    let level = [1.0, 0.0, 0.0, 0.0];
    let (table, cup) = (table(), cup());
    let start = State::at([0.0, 0.0, 0.0 - table.lowest(level)], 293.15);
    scene.add(table, start).unwrap();
    let mut start = State::at([cm(30.0), 0.0, cm(75.01) - cup.lowest(level)], 293.15);
    start.velocity = [1.8, 0.0, 0.0];
    scene.add(cup, start).unwrap();
    for (a, b) in [
        (CERAMIC, CONCRETE),
        (CERAMIC, CERAMIC),
        (CERAMIC, OAK),
        (OAK, CONCRETE),
    ] {
        for (property, value) in [
            (PairProperty::Restitution, 0.4),
            (PairProperty::StaticFriction, 0.5),
            (PairProperty::KineticFriction, 0.4),
        ] {
            scene.assume_between(a, b, property, value).unwrap();
        }
    }

    let run = example("kitchen.phys").scene("Slide").unwrap();
    // Long enough for the first pieces to break off.
    let seconds = 0.624;
    assert!(seconds < run.duration);
    let end = assert_same(run.scene, scene, seconds);
    assert!(end.breaks().len() > 2 && end.hits().len() > 2);
}

/// The hammer swings as fast as its fall gives, and breaks the bar.
#[test]
fn a_hammer_from_a_file_swings_on_its_hinge() {
    let library = Library::builtin().unwrap();
    let surroundings = Surroundings {
        floor: Some(Floor::level("structural_steel", 0.0)),
        ..Surroundings::earth()
    };
    let mut scene = Scene::empty(surroundings, library, Tolerances::default()).unwrap();
    let size = [cm(4.0), cm(4.0), cm(30.0)];
    let bar = Object::new("bar", "bar", piece(Shape::Box { size }, "concrete_c30"));
    let start = State::at([cm(-7.5), 0.0, cm(15.0)], 293.15);
    scene.add(bar, start).unwrap();
    let hammer = hammer();
    let (mass, reach) = (hammer.mass(), hammer.balance_point()[2] + cm(15.0));
    let around = hammer.inertia()[1] + mass * reach * reach;
    let (sin, cos) = deg(45.0).sin_cos();
    let start = State {
        orientation: [cos, 0.0, sin, 0.0],
        ..State::at([cm(28.7), 0.0, cm(50.0)], 293.15)
    };
    let end = hammer.spot(&Spot::of("handle", Side::Bottom)).unwrap();
    let index = scene.add(hammer, start).unwrap();
    let at = scene.world_point(index, end);
    assert!((at[0] - (cm(28.7) - reach)).abs() < 1e-12 && (at[2] - cm(50.0)).abs() < 1e-12);
    let pin = Hinge {
        at,
        axis: [0.0, 1.0, 0.0],
        length: cm(4.0),
    };
    scene.hinge(index, None, pin).unwrap();
    for (property, steel, concrete) in [
        (PairProperty::Restitution, 0.3, 0.3),
        (PairProperty::StaticFriction, f64::NAN, 0.6),
        (PairProperty::KineticFriction, 0.4, 0.5),
    ] {
        let bar = "concrete_c30";
        // The library knows how well steel holds on concrete.
        if steel.is_finite() {
            (scene.assume_between("structural_steel", bar, property, steel)).unwrap();
        }
        scene.assume_between(bar, bar, property, concrete).unwrap();
        scene.assume_between(bar, OAK, property, concrete).unwrap();
    }

    let run = example("pendulum.phys").scene("Swing").unwrap();
    assert_eq!(run.duration, 1.0);
    let end = assert_same(run.scene, scene, run.duration);
    assert_eq!(end.breaks()[0].into, ["bar", "bar/bar-b"]);

    // Just before the hit, 0.9 degrees from the lowest point.
    let mut run = example("pendulum.phys").scene("Swing").unwrap();
    run.scene.advance(0.33).unwrap();
    assert!(run.scene.hits().is_empty() && run.scene.breaks().is_empty());
    let speed = (2.0 * mass * 9.80665 * reach / around).sqrt();
    let spin = run.scene.state_of(index).spin[1];
    assert!((spin / speed - 1.0).abs() < 0.001, "{spin} {speed}");
}

#[test]
fn a_hinge_can_be_placed_by_a_side_or_by_numbers() {
    let scene = |hinge: &str| {
        let source = format!(
            "{CUBE}
             scene S for 1<s> {{
                 temperature: 293<K>
                 hinge b{hinge}
                 place a = Cube() {{ at: (0, 0, 1)<m> }}
                 place b = Cube() {{ at: (0, 0, 1.2)<m>, turn: 90<deg>, around: (0, 0, 1) }}
             }}"
        );
        module(&source).scene("S").unwrap().scene.hinges()
    };
    let side = scene(".right to a { axis: (0, 0, 2), length: 30<cm>, shift: (1, 2)<cm> }");
    // After the turn, its right side points along y, and its y along minus x.
    let half = side[0].position[1];
    let numbers = format!(
        " to a {{ axis: (0, 0, 1), length: 0.3<m>, at: (-1, {}, 122)<cm> }}",
        100.0 * half
    );
    let numbers = scene(&numbers);
    assert_eq!(side[0].between, ["a", "b"]);
    assert!(half > 0.0);
    for (one, other) in [
        (side[0].position, numbers[0].position),
        (side[0].axis, numbers[0].axis),
        (side[0].axis, [0.0, 0.0, 1.0]),
    ] {
        assert!((0..3).all(|k| (one[k] - other[k]).abs() < 1e-12));
    }
}

#[test]
fn the_starter_files_have_no_problems_and_stay_in_one_piece_at_rest() {
    for name in ["cup.phys", "table.phys", "hammer.phys", "kitchen.phys"] {
        assert_eq!(example(name).check(), [], "{name}");
    }
    for (name, scene) in [("table.phys", "Stand"), ("kitchen.phys", "Rest")] {
        let mut run = example(name).scene(scene).unwrap();
        run.scene.advance(run.duration).unwrap();
        assert!(run.scene.is_at_rest(), "{name}");
        assert_eq!(run.scene.breaks(), [], "{name}");
        let loads = run.scene.loads();
        assert!(!loads.is_empty() && loads.iter().all(|load| load.share < 0.1));
    }
}

/// Parameters change an object, and parts of parts keep their names.
#[test]
fn objects_are_made_of_objects() {
    let module = module(
        "object Bar(length: 10<cm>, of: pmma) {
             piece bar { shape: box(length, 1<cm>, 1<cm>), material: of }
         }
         object Pair(length: 20<cm>) {
             part low = Bar(length)
             part high = Bar(length: 0.5 * length, of: structural_steel)
             connect high to low.top { glue: pmma, thickness: 0.1<mm>, turn: 180<deg> }
         }
         object Two {
             part a = Pair()
             part b = Pair(10<cm>)
             connect b.low to a.high.top { glue: pmma, thickness: 0.1<mm> }
         }",
    );
    assert_eq!(module.check(), []);
    let two = module.object("Two").unwrap();
    let names: Vec<&str> = two.pieces().map(|(name, _)| name).collect();
    assert_eq!(names, ["a/low", "a/high", "b/low", "b/high"]);
    let size = |name: &str| two.piece(name).unwrap().shape();
    let bar = |length: f64| Shape::Box {
        size: [length, cm(1.0), cm(1.0)],
    };
    assert_eq!(size("a/low"), bar(cm(20.0)));
    assert_eq!(size("b/high"), bar(0.5 * cm(10.0)));
    assert_eq!(two.piece("b/high").unwrap().material().id, STEEL);
    // Each bar is 1 cm high, with 0.1 mm of glue in between.
    let ([_, _, z], _) = two.place_of("b/high").unwrap();
    assert!((z - 0.0303).abs() < 1e-12, "{z}");
}

#[test]
fn an_object_can_stand_on_a_corner_and_the_floor_can_tilt() {
    let module = module(
        "object Cube { piece cube { shape: box(2<cm>, 2<cm>, 2<cm>), material: pmma } }
         scene S for 1<s> {
             let up = 3<cm>
             floor: structural_steel
             floor_height: -1<m>
             floor_normal: (3, 0, 4)
             gravity: (0, 1, -2)<m/s^2>
             temperature: 300<K>
             rebound_tolerance: 2<mm>
             place cube = Cube() {
                 stands_at: (1<cm>, 0<m>, up), turn: 45<deg>, around: (2, 0, 0),
                 velocity: (1, 0, 0)<m/s>, temperature: 310<K>
             }
         }",
    );
    let run = module.scene("S").unwrap();
    let state = run.scene.state_of(0);
    let expected = [0.01, 0.0, 0.03 + 0.01 * 2.0_f64.sqrt()];
    for (got, want) in state.position.iter().zip(expected) {
        assert!((got - want).abs() < 1e-12, "{state:?}");
    }
    assert_eq!(state.temperature_k, 310.0);
    let floor = Floor {
        material: STEEL.to_string(),
        normal: [0.6, 0.0, 0.8],
        offset: -1.0,
    };
    let surroundings = Surroundings {
        floor: Some(floor),
        gravity: [0.0, 1.0, -2.0],
        air: None,
    };
    let tolerances = Tolerances {
        rebound_height: 2e-3,
        ..Tolerances::default()
    };
    let library = Library::builtin().unwrap();
    let mut scene = Scene::empty(surroundings, library, tolerances).unwrap();
    let cube = Object::new("cube", "cube", module.object("Cube").unwrap());
    assert_eq!(scene.add(cube, state), Ok(0));
    assert_eq!(run.scene.energy(), scene.energy());
}

const CUBE: &str = "object Cube(size: 2<cm>) {
    piece cube { shape: box(size, size, size), material: pmma }
}
";

/// The place and the message of the only problem in a file.
fn problem(source: &str) -> (String, String) {
    let source = format!("{CUBE}{source}");
    let library = Library::builtin().unwrap();
    let problems = match Module::new("test.phys".as_ref(), &source, library) {
        Ok(module) => module.check(),
        Err(problems) => problems,
    };
    let [problem] = problems.as_slice() else {
        panic!("{source}\n{problems:?}");
    };
    let line = source.lines().nth(problem.line - 1).unwrap();
    let rest = line.chars().skip(problem.column - 1).collect();
    (rest, problem.message.clone())
}

#[test]
fn problems_in_objects_are_named_where_they_are() {
    let two = "piece a { shape: sphere(1<cm>), material: pmma }
               part b = Cube()";
    let fixed = "glue: pmma, thickness: 1<mm>";
    for (body, at, message) in [
        ("", "object A", "at least one piece"),
        (
            "piece a { material: pmma }",
            "piece a",
            "`shape` is missing",
        ),
        (
            "piece a { shape: cone(1<cm>), material: pmma }",
            "cone",
            "a shape is `sphere(radius)`, `cylinder(radius, height)`, `tube(radius, height, wall)`",
        ),
        (
            "piece a { shape: tube(radius: 4<cm>, height: 8<cm>), material: pmma }",
            "tube",
            "`wall` is missing",
        ),
        (
            "piece a { shape: tube(4<cm>, 8<cm>, 4<cm>), material: pmma }",
            "piece a",
            "tube wall 0.04 must be smaller than its radius 0.04",
        ),
        (
            "piece a { shape: sphere(1<s>), material: pmma }",
            "1<s>",
            "`radius` needs a length such as 2<cm>, not 1 s",
        ),
        (
            "piece a { shape: sphere(-1<m>), material: pmma }",
            "piece a",
            "finite and positive",
        ),
        (
            "piece a { shape: sphere(1<m>), material: cheese }",
            "cheese",
            "neither a name in this block nor a material",
        ),
        (
            "piece a { shape: sphere(1<m>), colour: 1 }",
            "colour",
            "no setting `colour`, only shape, material",
        ),
        ("part a = Ball()", "part a", "there is no object `Ball`"),
        ("part a = A()", "part a", "`A` would contain itself"),
        (
            "part a = Cube(1<kg>)",
            "1<kg>",
            "`size` of Cube is a value like 0.02 m, not 1 kg",
        ),
        (
            "part a = Cube(edge: 1<m>)",
            "1<m>",
            "Cube has no `edge`, only size",
        ),
        ("part a = Cube(1<m>, 2<m>)", "part a", "1 values at most"),
    ] {
        let (rest, got) = problem(&format!("object A {{\n{body}\n}}"));
        assert!(rest.starts_with(at), "{body}: {rest}");
        assert!(got.contains(message), "{body}: {got}");
    }
    for (connect, message) in [
        (String::new(), "`b` is not connected to the rest"),
        (format!("connect b to a {{ {fixed} }}"), "say to which side"),
        (
            format!("connect c to a.top {{ {fixed} }}"),
            "there is no part `c`",
        ),
        (
            format!("connect a to b.top {{ {fixed} }}"),
            "`b` is not connected yet",
        ),
        (format!("connect b to a.top {{ {fixed} }}"), "no flat"),
        (
            format!("connect b.cube to a.top {{ {fixed} }}"),
            "without `cube`",
        ),
        (
            "connect b to a.top { glue: pmma }".to_string(),
            "`thickness` is missing",
        ),
    ] {
        let (_, got) = problem(&format!("object A {{\n{two}\n{connect}\n}}"));
        assert!(got.contains(message), "{connect}: {got}");
    }
}

#[test]
fn a_ring_and_an_unnamed_piece_are_explained() {
    let source = format!(
        "{CUBE}
         object Two {{
             part a = Cube()
             part b = Cube()
             connect b to a.top {{ glue: pmma, thickness: 1<mm> }}
         }}
         object Three {{
             part two = Two()
             part c = Cube()
             connect c to two.top {{ glue: pmma, thickness: 1<mm> }}
         }}
         object Ring {{
             part a = Cube()
             part b = Cube()
             connect b to a.top {{ glue: pmma, thickness: 1<mm> }}
             connect a to b.top {{ glue: pmma, thickness: 1<mm> }}
         }}"
    );
    let problems = module(&source).check();
    let messages: Vec<&str> = problems.iter().map(|p| &*p.message).collect();
    let [three, ring] = messages[..] else {
        panic!("{messages:?}");
    };
    assert_eq!(three, "name one piece of `two`: `two.a`, `two.b`");
    assert!(ring.contains("rings are not possible"), "{ring}");
}

#[test]
fn problems_in_scenes_are_named_where_they_are() {
    let placed = "temperature: 293<K>\nplace a = Cube() { at: (0, 0, 1)<m> }";
    for (body, at, message) in [
        ("temperature: 293<K>".to_string(), "scene S", "no object"),
        (
            "place a = Cube() { at: (0, 0, 1)<m> }".to_string(),
            "place a",
            "`a` needs a temperature",
        ),
        (
            "place a = Cube() { temperature: 293<K> }".to_string(),
            "place a",
            "either `at`",
        ),
        (
            "place a = Cube() { at: (0, 1)<m>, temperature: 293<K> }".to_string(),
            "(0, 1)<m>",
            "3 values, each a length",
        ),
        (
            "place a = Cube() { at: (0, 0, 1)<m>, temperature: 293<K>, turn: 1<rad> }".to_string(),
            "1<rad>",
            "both `turn` and `around`",
        ),
        (
            "place a = Cube() { at: (0, 0, 1)<m>, temperature: 293<K>, b.temperature: 1<K> }"
                .to_string(),
            "b.temperature",
            "a has no piece b",
        ),
        (
            format!("{placed}\nplace a = Cube() {{ at: (0, 0, 2)<m> }}"),
            "place a = Cube() { at: (0, 0, 2)",
            "already has an object called a",
        ),
        (
            format!("{placed}\nwind: 3<m/s>"),
            "wind",
            "no setting `wind`",
        ),
        (
            format!("{placed}\nfloor_height: 1<m>"),
            "1<m>",
            "what the floor is made of",
        ),
        (
            format!("{placed}\nair_temperature: 300<K>"),
            "300<K>",
            "needs both",
        ),
        (
            format!("{placed}\nassume restitution of pmma: 0.5"),
            "assume",
            "belongs to two materials",
        ),
        (
            format!("{placed}\nassume fracture_energy of pmma: 5<Pa>"),
            "5<Pa>",
            "a value in J/m^2",
        ),
        (
            format!("{placed}\nassume fracture_energy of cheese: 5<J/m^2>"),
            "assume",
            "no material `cheese`",
        ),
        (
            format!("{placed}\nhinge b to a {{ axis: (0, 0, 1), length: 1<cm> }}"),
            "hinge b",
            "no object `b`",
        ),
        (
            format!("{placed}\nhinge a to b {{ axis: (0, 0, 1), length: 1<cm> }}"),
            "hinge a",
            "no object `b`",
        ),
        (
            format!("{placed}\nhinge a to floor {{ axis: (0, 0, 1), length: 1<cm> }}"),
            "hinge a",
            "either `hinge a` with `at`, or a side",
        ),
        (
            format!("{placed}\nhinge a.top to floor {{ length: 1<cm> }}"),
            "hinge a",
            "`axis` is missing",
        ),
        (
            format!("{placed}\nhinge a.top to floor {{ axis: (0, 0, 0), length: 1<cm> }}"),
            "(0, 0, 0)",
            "no direction",
        ),
        (
            format!("{placed}\nhinge a.top to floor {{ axis: (0, 0, 1), length: 1<cm> }}"),
            "hinge a",
            "to hold it",
        ),
        (
            format!("{placed}\nhinge a.lid.top to floor {{ axis: (0, 0, 1), length: 1<cm> }}"),
            "hinge a",
            "a has no piece lid",
        ),
        (
            format!("{placed}\nassume colour of pmma: 5"),
            "assume",
            "colour cannot be assumed, only one of",
        ),
    ] {
        let (rest, got) = problem(&format!("scene S for 1<s> {{\n{body}\n}}"));
        assert!(rest.starts_with(at), "{body}: {rest}");
        assert!(got.contains(message), "{body}: {got}");
    }
    let (rest, got) = problem(&format!("scene S for 1<m> {{\n{placed}\n}}"));
    assert_eq!((&rest[..4], &got[..14]), ("1<m>", "`the duration`"));
}

/// A folder that goes away again.
struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let name = format!("physis-blocks-{name}-{}", std::process::id());
        let path = std::env::temp_dir().join(name);
        fs::create_dir_all(path.join("parts")).unwrap();
        Self(path)
    }

    fn write(&self, name: &str, source: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, source).unwrap();
        path
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn open(path: &Path) -> Result<Module, Vec<String>> {
    let source = fs::read_to_string(path).unwrap();
    let module = Module::new(path, &source, Library::builtin().unwrap());
    module.map_err(|found| found.into_iter().map(|p| p.message).collect())
}

/// A file sees the objects of the files that it imports, but not what those
/// import, and files can import each other.
#[test]
fn imports_are_read_next_to_the_file() {
    let folder = Folder::new("imports");
    folder.write(
        "parts/cube.phys",
        &format!("import \"../main.phys\"\n{CUBE}"),
    );
    folder.write(
        "parts/pair.phys",
        "import \"cube.phys\"
         object Pair {
             part a = Cube()
             part b = Cube(1<cm>)
             connect b to a.top { glue: pmma, thickness: 1<mm> }
         }
         scene Ignored for 0<s> { }",
    );
    let main = folder.write(
        "main.phys",
        "import \"parts/pair.phys\"
         import \"parts/../parts/pair.phys\"
         object Own { part pair = Pair() }",
    );
    let read = open(&main).unwrap();
    assert_eq!(read.check(), []);
    assert_eq!(read.scenes().count(), 0);
    assert_eq!(read.objects().collect::<Vec<_>>(), ["Own"]);
    assert_eq!(read.object("Own").unwrap().pieces().count(), 2);

    folder.write(
        "main.phys",
        "import \"parts/pair.phys\" object Own { part a = Cube() }",
    );
    let problems = open(&main).unwrap().check();
    assert!(problems[0].message.contains("there is no object `Cube`"));
}

#[test]
fn problems_with_imports_are_explained() {
    let folder = Folder::new("problems");
    let main = folder.write("main.phys", "import \"none.phys\"");
    assert!(open(&main).unwrap_err()[0].starts_with("cannot read"));

    folder.write("other.phys", CUBE);
    folder.write("main.phys", &format!("import \"other.phys\"\n{CUBE}"));
    let clash = open(&main).unwrap_err();
    assert!(
        clash[0].starts_with("there are two objects `Cube`"),
        "{clash:?}"
    );

    folder.write("other.phys", "domain D : Volume2D<m>");
    let mixed = open(&main).unwrap_err();
    assert!(mixed[0].contains("holds only `import`"), "{mixed:?}");

    // What goes wrong inside an imported object names both places.
    folder.write("other.phys", CUBE);
    folder.write(
        "main.phys",
        "import \"other.phys\"\nobject A { part a = Cube(-1<m>) }",
    );
    let problems = open(&main).unwrap().check();
    let [problem] = problems.as_slice() else {
        panic!("{problems:?}");
    };
    assert!(problem.path.ends_with("other.phys") && problem.line == 2);
    assert!(problem.message.contains("(building `a` at "));
    assert!(problem.message.contains("main.phys:2:12)"), "{problem}");
}

/// A run that lacks a value stops, and says how a file can supply it.
#[test]
fn a_missing_value_can_be_assumed_as_the_message_says() {
    let source = |more: &str| {
        format!(
            "{CUBE}scene S for 1<s> {{
                 floor: oak_along_grain
                 temperature: 293.15<K>
                 place cube = Cube() {{ stands_at: (0, 0, 10)<cm> }}
                 {more}
             }}"
        )
    };
    let mut assumed = String::new();
    let mut missing = Vec::new();
    for _ in 0..5 {
        let mut run = module(&source(&assumed)).scene("S").unwrap();
        let Err(error) = run.scene.advance(run.duration) else {
            break;
        };
        let text = explain(&error);
        let (_, line) = text.split_once("add this to the scene: ").unwrap();
        missing.push(line.to_string());
        assumed += &format!("{}\n", line.replace("VALUE", "0.4"));
    }
    assert!(!missing.is_empty() && missing.len() < 5, "{missing:?}");
    let expected = "assume restitution of oak_along_grain and pmma: VALUE";
    let swapped = "assume restitution of pmma and oak_along_grain: VALUE";
    assert!(
        missing[0] == expected || missing[0] == swapped,
        "{missing:?}"
    );
}
