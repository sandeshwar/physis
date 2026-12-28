//! A ball hits one end of a free bar. Split the bar through its centre
//! once the impulse on it exceeds the specified failure threshold.
use physis_sim::{
    contact::{Body, World},
    geometry::Mesh,
};

fn main() -> Result<(), String> {
    let mut world = World::new([0.; 3]);
    let mesh = Mesh::from_obj(include_str!("../../../examples/simulation/bar.obj"))?;
    let mut bar = Body::uniform_mesh(mesh, 3.)?;
    bar.restitution = 0.8;
    bar.friction = 0.;
    let id = world.add(bar);
    let mut ball = Body::sphere([0.45, 0., 0.7], 0.1, 1.);
    ball.velocity[2] = -5.;
    ball.restitution = 0.8;
    world.add(ball);
    // With no gravity, links or other loads, Δp on the bar equals the
    // net impulse delivered by the ball over the sampling interval.
    let threshold = 2.; // N s
    for _ in 0..240 {
        let before = world.bodies()[id].velocity;
        world.step(1. / 600.)?;
        let bar = &world.bodies()[id];
        let impulse = bar.mass
            * bar
                .velocity
                .iter()
                .zip(before)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt();
        if impulse >= threshold {
            let ids = world.fracture(id, [1., 0., 0.], 0.)?;
            println!(
                "Cut at {:.6} s after a {impulse:.6} N s impact",
                world.time()
            );
            world.step(0.25)?;
            for i in ids {
                let piece = &world.bodies()[i];
                println!(
                    "Body {i}, {:.6} kg, centre {:.6?} m",
                    piece.mass, piece.position
                );
            }
            return Ok(());
        }
    }
    Err("impact did not reach the threshold".into())
}
