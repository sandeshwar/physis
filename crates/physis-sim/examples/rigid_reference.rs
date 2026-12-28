//! Native timed loop for scripts/benchmark-physics.py. Keep initial conditions
//! and output metrics aligned with the independent MuJoCo implementation.
use physis_sim::contact::{Body, World};
use std::time::Instant;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let name = args.next().ok_or("expected fall, land or stack")?;
    let (layers, steps) = match name.as_str() {
        "fall" => (1, 96),
        "land" => (1, 480),
        "stack" => (4, 480),
        _ => return Err("unknown fixture".into()),
    };
    let n: usize = args
        .next()
        .and_then(|s| s.parse().ok())
        .filter(|n| (1..=2048).contains(n))
        .ok_or("expected 1..=2048 spheres")?;
    let dt = 1. / 240.;
    let g = 9.81;
    let mut w = World::new([0., 0., -g]);
    for i in 0..n {
        let j = i / layers;
        let height = if name == "stack" {
            0.1 + 0.2 * (i % layers) as f64
        } else {
            1.5
        };
        let p = [(j % 16) as f64 * 0.5, (j / 16) as f64 * 0.5, height];
        let mut b = Body::sphere(p, 0.1, 1.);
        b.friction = 0.;
        b.restitution = 0.;
        w.add(b);
    }
    if name != "fall" {
        let mut floor = Body::plane([0., 0., 1.], 0.);
        floor.friction = 0.;
        floor.restitution = 0.;
        w.add(floor);
    }
    let start = Instant::now();
    for _ in 0..steps {
        w.step(dt)?;
    }
    let seconds = start.elapsed().as_secs_f64();
    let t = steps as f64 * dt;
    let mut dz = 0.0_f64;
    let mut dv = 0.0_f64;
    for (i, b) in w.bodies()[..n].iter().enumerate() {
        let (z, v) = if name == "fall" {
            (1.5 - 0.5 * g * t * t, -g * t)
        } else {
            (0.1 + 0.2 * (i % layers) as f64, 0.)
        };
        dz = dz.max((b.position[2] - z).abs());
        dv = dv.max((b.velocity[2] - v).abs());
    }
    println!("{seconds} {dz} {dv}");
    Ok(())
}
