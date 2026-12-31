//! A hot steel ball and a tumbling steel block dropped on a steel floor.
//!
//! Run with `cargo run --release -p physis-blocks --example one_piece`.

use physis_blocks::{
    Air, BlockError, Floor, Library, PairProperty, Piece, Scene, Shape, State, Surroundings,
};

fn main() -> Result<(), BlockError> {
    let library = Library::builtin()?;
    let surroundings = Surroundings {
        floor: Some(Floor::level("structural_steel", 0.0)),
        air: Some(Air {
            temperature_k: 293.15,
            heat_transfer: 10.0,
        }),
        ..Surroundings::earth()
    };
    let turned = {
        let q: [f64; 4] = [0.9, 0.3, 0.2, 0.1];
        let length = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        q.map(|x| x / length)
    };
    let shapes = [
        ("ball", Shape::Sphere { radius: 0.05 }),
        (
            "block",
            Shape::Box {
                size: [0.1, 0.06, 0.04],
            },
        ),
    ];
    for (name, shape) in shapes {
        let piece = Piece::new(shape, "structural_steel", &library)?;
        println!("== {name}, {:.3} kg", piece.mass());
        let mut start = State::at([0.0, 0.0, 1.0], 373.15);
        if name == "block" {
            start.orientation = turned;
        }
        let mut scene = Scene::new(piece, start, surroundings.clone(), library.clone())?;
        if let Err(missing) = scene.advance(10.0) {
            println!("stopped at {:.3} s: {missing}", scene.time());
            println!("going on with an assumed restitution of 0.7");
            scene.assume(PairProperty::Restitution, 0.7)?;
            scene.advance(10.0)?;
        }
        scene.advance(600.0)?;
        let state = scene.state();
        println!(
            "after {:.0} s: at rest {}, {:.2} K",
            scene.time(),
            scene.is_at_rest(),
            state.temperature_k
        );
        println!("{}", scene.report());
    }
    Ok(())
}
