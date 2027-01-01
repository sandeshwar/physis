//! Runs of published experiments. Nothing here is fitted: sizes, friction and bounce are
//! the published ones, and the limits come from how far the measurements are apart.

use physis_blocks::{
    Floor, Glue, Joint, Library, Object, PairProperty, Piece, Scene, Shape, Side, Spot, State,
    Surroundings, Tolerances,
};

const ACRYLIC: &str = "pmma";
const CONCRETE: &str = "concrete_c30";
const GLASS: &str = "soda_lime_glass";
const GRANITE: &str = "granite";
const OAK: &str = "oak_along_grain";
const STEEL: &str = "structural_steel";
const ROOM: f64 = 293.15;
const GRAVITY: f64 = 9.806_65;

fn block(size: [f64; 3], material: &str) -> Piece {
    let library = Library::builtin().unwrap();
    Piece::new(Shape::Box { size }, material, &library).unwrap()
}

/// A scene where all pairs of these materials have the same bounce and friction.
fn scene(floor: Option<&str>, pairs: &[(&str, &str, f64, f64)]) -> Scene {
    let surroundings = Surroundings {
        floor: floor.map(|material| Floor::level(material, 0.0)),
        ..Surroundings::earth()
    };
    let library = Library::builtin().unwrap();
    let mut scene = Scene::empty(surroundings, library, Tolerances::default()).unwrap();
    for &(a, b, restitution, friction) in pairs {
        for (property, value) in [
            (PairProperty::Restitution, restitution),
            (PairProperty::StaticFriction, friction),
            (PairProperty::KineticFriction, friction),
        ] {
            scene.assume_between(a, b, property, value).unwrap();
        }
    }
    scene
}

/// How fast the fall runs along a row of dominoes, as a multiple of `sqrt(g height)`.
/// The gap is a part of their height.
///
/// The dominoes have the shape of those of McLachlan et al. (1983), with a thickness of
/// 0.179 of their height, and the friction of 0.2 that van Leeuwen measured. Nobody
/// published how they bounce; 0 and 0.6 give speeds within 1 % of each other. They do
/// not slide on the floor.
fn speed_of_the_fall(gap: f64) -> f64 {
    const COUNT: usize = 12;
    let height = 0.048;
    let thick = 0.179 * height;
    let apart = thick + gap * height;
    let mut scene = scene(
        Some(OAK),
        &[(ACRYLIC, ACRYLIC, 0.0, 0.2), (ACRYLIC, OAK, 0.0, 0.8)],
    );
    for number in 0..COUNT {
        let mut state = State::at([number as f64 * apart, 0.0, 0.5 * height], ROOM);
        if number == 0 {
            let spin = 8.0;
            state.spin = [0.0, spin, 0.0];
            state.velocity = [spin * 0.5 * height, 0.0, spin * 0.5 * thick];
        }
        let domino = block([thick, 0.5 * height, height], ACRYLIC);
        scene
            .add(Object::new(&format!("d{number}"), "body", domino), state)
            .unwrap();
    }
    // When a domino is first hit by the one before it.
    let hit = |scene: &Scene, number: usize| {
        let names = [number - 1, number].map(|n| format!("d{n}"));
        let between = |hit: &&physis_blocks::Hit| names.iter().all(|n| hit.between.contains(n));
        scene.hits().iter().find(between).map(|hit| hit.time)
    };
    while hit(&scene, COUNT - 1).is_none() {
        scene.advance(0.005).unwrap();
        assert!(scene.time() < 1.0, "the fall stopped");
    }
    let record = scene.energy();
    assert!(record.unexplained_motion().abs() < 1e-3 * record.start);
    // The first few still depend on how the row was started.
    let [from, to] = [COUNT / 2, COUNT - 1];
    let time = hit(&scene, to).unwrap() - hit(&scene, from).unwrap();
    (to - from) as f64 * apart / time / (GRAVITY * height).sqrt()
}

/// Measured at a gap of 0.54: 1.1 by McLachlan et al., and 1.50 by Larham
/// (arXiv:0803.2898, table 1), whose dominoes had another shape and an unknown friction.
#[test]
fn a_row_of_dominoes_falls_as_fast_as_measured() {
    let speed = speed_of_the_fall(0.54);
    assert!((1.1..1.5).contains(&speed), "{speed}");
}

/// At a gap of 0.25, between 1.1 and 1.6 was measured.
#[test]
fn close_dominoes_fall_as_fast_as_measured() {
    let speed = speed_of_the_fall(0.25);
    assert!((1.1..1.6).contains(&speed), "{speed}");
}

/// Yilmaz et al., International Journal of Civil Engineering 12(4), 2014: beams of
/// 710 x 150 x 150 mm on supports 590 mm apart broke at 14.35 kN in the middle.
const SPAN: f64 = 0.59;
const BROKE_AT: f64 = 14_350.0;

/// The beam under a weight that presses with this force.
fn loaded_beam(force: f64) -> Scene {
    let library = Library::builtin().unwrap();
    let size = [0.71, 0.15, 0.15];
    let glue = Glue {
        material: ACRYLIC.into(),
        thickness: 1e-4,
    };
    let joint = |base, side| Joint::new(base, Spot::on(side), glue.clone());
    let mut beam = Object::new("beam", "beam", block(size, CONCRETE));
    // The beam lay on rollers. Glass on granite can slide freely, since nobody measured
    // its friction. Feet that grip would hold the beam like those of an arch.
    for (name, x) in [("left", -0.5 * SPAN), ("right", 0.5 * SPAN)] {
        let spot = Spot::of("beam", Side::Bottom).shifted([x, 0.0]);
        let support = block([0.01, 0.15, 0.01], GLASS);
        beam.glue(name, support, &joint(spot, Side::Top), &library)
            .unwrap();
    }
    let post = block([0.01, 0.15, 0.05], STEEL);
    beam.glue(
        "post",
        post,
        &joint(Spot::of("beam", Side::Top), Side::Bottom),
        &library,
    )
    .unwrap();
    let density = block([1.0; 3], STEEL).mass();
    let high = force / GRAVITY / density / (0.5 * 0.5);
    let weight = block([0.5, 0.5, high], STEEL);
    beam.glue(
        "weight",
        weight,
        &joint(Spot::of("post", Side::Top), Side::Bottom),
        &library,
    )
    .unwrap();
    let mut scene = scene(
        Some(GRANITE),
        &[
            (GLASS, GRANITE, 0.0, 0.0),
            (CONCRETE, GRANITE, 0.0, 0.5),
            (CONCRETE, CONCRETE, 0.0, 0.5),
        ],
    );
    let lowest = beam.lowest([1.0, 0.0, 0.0, 0.0]);
    scene
        .add(beam, State::at([0.0, 0.0, 1e-5 - lowest], ROOM))
        .unwrap();
    for _ in 0..20 {
        if scene.breaks().is_empty() {
            scene.advance(0.005).unwrap();
        }
    }
    scene
}

/// The library has the strength of concrete that is pulled apart, for a better concrete
/// than this one. Beams of this size hold about 1.4 times as much by the same standard, so
/// the calculation errs on the safe side: it breaks at about three quarters of the
/// measured load.
#[test]
fn a_concrete_beam_breaks_below_the_measured_load() {
    assert!(loaded_beam(0.7 * BROKE_AT).breaks().is_empty());
    let scene = loaded_beam(BROKE_AT);
    let found = &scene.breaks()[0];
    assert_eq!(found.load.of, "beam/beam");
}

/// Two glass balls of 3.18 mm that graze each other. Returns how fast their surfaces slide
/// along each other before and after, both as parts of the closing speed.
fn grazing(sideways: f64) -> [f64; 2] {
    // Foerster et al., Physics of Fluids 6, 1108 (1994).
    let (bounce, friction) = (0.97, 0.092);
    let mut scene = scene(None, &[(GLASS, GLASS, bounce, friction)]);
    let radius = 0.5 * 3.18e-3;
    let closing = 1.0;
    let library = Library::builtin().unwrap();
    for (number, side) in [(0, -1.0), (1, 1.0)] {
        let mut state = State::at([side * (radius + 1e-9), 0.0, 0.0], ROOM);
        state.velocity = [-side * 0.5 * closing, -side * 0.5 * sideways, 0.0];
        let ball = Piece::new(Shape::Sphere { radius }, GLASS, &library).unwrap();
        scene
            .add(Object::new(&format!("ball{number}"), "body", ball), state)
            .unwrap();
    }
    scene.advance(1e-4).unwrap();
    let [a, b] = [scene.state_of(0), scene.state_of(1)];
    // The balls turn about z. Where they touch, both spins move the surfaces.
    let slides = a.velocity[1] - b.velocity[1] + radius * (a.spin[2] + b.spin[2]);
    let apart = b.velocity[0] - a.velocity[0];
    assert!((apart / closing - bounce).abs() < 1e-5, "{apart}");
    [sideways / closing, slides / closing]
}

/// Where the balls slide all through the hit, the measurements lie on a line that is given
/// by bounce and friction. Steeper hits bounce back sideways as well, by 0.44 of their
/// sliding speed. Rigid balls do not do that: theirs just stop sliding.
#[test]
fn glass_balls_graze_each_other_as_measured() {
    for sideways in [0.8, 1.2, 2.0] {
        let [before, after] = grazing(sideways);
        // The friction is known to 0.006, the bounce to 0.01.
        let (line, known) = (3.5 * 0.092 * 1.97, 3.5 * (0.006 * 1.97 + 0.092 * 0.01));
        assert!((before - after - line).abs() < known, "{before} {after}");
    }
    let [_, after] = grazing(0.3);
    assert!(after.abs() < 1e-6, "{after}");
}
