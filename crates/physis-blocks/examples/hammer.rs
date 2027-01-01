//! A hammer glued together from two pieces falls onto a block, while its warm
//! head heats the handle. Then a cold one falls from greater and greater
//! heights, until it breaks.
//!
//! Run with `cargo run --release -p physis-blocks --example hammer`.

use physis_blocks::{
    Air, BlockError, Failure, Floor, Glue, Joint, Library, Object, PairProperty, Piece, Scene,
    Shape, Side, Spot, State, Surroundings, Tolerances,
};

const STEEL: &str = "structural_steel";
const OAK: &str = "oak_along_grain";

fn hammer(library: &Library) -> Result<Object, BlockError> {
    let handle = Shape::Cylinder {
        radius: 0.015,
        height: 0.3,
    };
    let head = Shape::Box {
        size: [0.1, 0.03, 0.03],
    };
    let mut hammer = Object::new("hammer", "handle", Piece::new(handle, OAK, library)?);
    let joint = Joint::new(
        Spot::on(Side::Top),
        Spot::on(Side::Bottom),
        // Acrylic glue sets to this polymer.
        Glue {
            material: "pmma".to_string(),
            thickness: 2e-4,
        },
    );
    hammer.glue("head", Piece::new(head, STEEL, library)?, &joint, library)?;
    Ok(hammer)
}

/// A scene with the hammer above a steel block, and its number.
fn above_a_block(
    library: &Library,
    hammer: Object,
    height: f64,
) -> Result<(Scene, usize), BlockError> {
    let surroundings = Surroundings {
        floor: Some(Floor::level(STEEL, 0.0)),
        air: Some(Air {
            temperature_k: 293.15,
            heat_transfer: 10.0,
        }),
        ..Surroundings::earth()
    };
    let mut scene = Scene::empty(surroundings, library.clone(), Tolerances::default())?;
    let block = Shape::Box {
        size: [0.12, 0.12, 0.08],
    };
    scene.add(
        Object::new("block", "block", Piece::new(block, STEEL, library)?),
        State::at([0.0, 0.0, 0.04], 293.15),
    )?;
    // Held level by the handle, turned over so that the head points down.
    let half = std::f64::consts::FRAC_PI_4;
    let mut start = State::at([-0.02, 0.01, height], 293.15);
    start.orientation = [half.cos(), 0.0, half.sin(), 0.0];
    start.spin = [0.0, 1.0, 0.0];
    let hammer = scene.add(hammer, start)?;
    // The library has no bounce for steel that hits slowly, and neither bounce
    // nor friction for oak that slides on steel.
    scene.assume_between(STEEL, STEEL, PairProperty::Restitution, 0.6)?;
    scene.assume_between(STEEL, OAK, PairProperty::Restitution, 0.5)?;
    scene.assume_between(STEEL, OAK, PairProperty::KineticFriction, 0.4)?;
    Ok((scene, hammer))
}

/// Drop it, and say how close the first second came to breaking it.
fn drop_from(library: &Library, height: f64) -> Result<bool, BlockError> {
    let (mut scene, _) = above_a_block(library, hammer(library)?, height)?;
    let end = (2.0 * height / 9.8).sqrt() + 0.2;
    while scene.time() < end && scene.breaks().is_empty() {
        scene.advance(0.01)?;
    }
    if let Some(first) = scene.breaks().first() {
        println!("{height:4.1} m: breaks into {}", first.into.join(" and "));
        println!(
            "        {} would have reached {:.2} of its strength ({:.2} to {:.2})",
            first.load.of, first.load.share, first.load.range[0], first.load.range[1]
        );
        return Ok(true);
    }
    let breaking = |load: &&physis_blocks::Load| load.failure == Failure::Breaks;
    let loads = scene.loads().iter().filter(breaking);
    if let Some(load) = loads.max_by(|a, b| a.share.total_cmp(&b.share)) {
        println!(
            "{height:4.1} m: holds, {} at {:.2} of its strength ({:.2} to {:.2})",
            load.of, load.share, load.range[0], load.range[1]
        );
    }
    Ok(false)
}

fn main() -> Result<(), BlockError> {
    let library = Library::builtin()?;
    let warm = hammer(&library)?;
    println!(
        "hammer: {:.3} kg, balance point {:.1} cm above the middle of the handle",
        warm.mass(),
        100.0 * warm.balance_point()[2]
    );
    let (mut scene, hammer) = above_a_block(&library, warm, 0.5)?;
    scene.set_temperature(hammer, "head", 333.15)?;
    scene.advance(5.0)?;
    println!("{}", scene.report());

    // Where the handle meets the head, and in its middle.
    println!("time     head     top of handle  middle of handle");
    for minutes in [0.0, 5.0, 25.0, 30.0] {
        if minutes > 0.0 {
            scene.advance(60.0 * minutes)?;
        }
        let celsius = |z: f64| {
            let inside = scene.temperature_in(hammer, [0.0, 0.0, z]);
            inside.map_or(f64::NAN, |kelvin| kelvin - 273.15)
        };
        println!(
            "{:5.0} s  {:5.1} °C  {:8.1} °C  {:11.1} °C",
            scene.time(),
            celsius(0.165),
            celsius(0.149),
            celsius(0.0)
        );
    }

    println!("the same hammer at room temperature, dropped from");
    for height in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0] {
        if drop_from(&library, height)? {
            break;
        }
    }
    Ok(())
}
