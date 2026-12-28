//! Median wall time per World::step on identical, separated bodies.
//! Run in release mode. The vertical line degenerates for fixed x sweeps.
use physis_sim::contact::{Body, World};
use std::time::Instant;
fn main() {
    for n in [128, 512, 2048] {
        for axis in 0..3 {
            let mut w = World::new([0.; 3]);
            for i in 0..n {
                let mut p = [0.; 3];
                p[axis] = i as f64;
                w.add(Body::sphere(p, 0.2, 1.));
            }
            w.step(0.001).unwrap();
            let mut times = [0.; 7];
            for sample in &mut times {
                let start = Instant::now();
                assert_eq!(w.step(0.001).unwrap().contacts, 0);
                *sample = start.elapsed().as_secs_f64() * 1e3;
            }
            times.sort_by(f64::total_cmp);
            println!("n={n} axis={axis} median {:.3} ms", times[3]);
        }
    }
}
