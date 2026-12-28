//! Scaling and accuracy check on a periodic heat equation with known solution.
use physis_discir::{
    Bounds, Grid2D, Location, Scalar2D, TimeScheme,
    parallel::{Backend, Diffusion, worker_main},
};
use std::{env, f64::consts::TAU, io, time::Instant};

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "--worker-v1") {
        return worker_main(&args[1..]);
    }
    let usage = || {
        io::Error::other(
            "usage: physis-diffusion [grid=512] [steps=100] [max_workers=4] [repeats=3]",
        )
    };
    let mut params = [512_usize, 100, 4, 3];
    for (i, s) in args.iter().enumerate() {
        *params.get_mut(i).ok_or_else(usage)? = s.parse().map_err(|_| usage())?;
    }
    let [n, steps, workers, repeats] = params;
    if !(2..=4096).contains(&n)
        || !(1..=1_000_000).contains(&steps)
        || !(1..=n.min(256)).contains(&workers)
        || !(1..=99).contains(&repeats)
    {
        return Err(usage());
    }
    let grid = Grid2D::square(1., n).map_err(io::Error::other)?;
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        1. + (TAU * x).cos() * (TAU * y).cos()
    });
    field.set_bounds(Bounds::periodic());
    let solver = Diffusion {
        diffusivity: 1.,
        dt: 0.2 * grid.dx().powi(2),
        time: TimeScheme::Heun,
    };
    let exact = (-2. * TAU.powi(2) * solver.dt * steps as f64).exp();
    let exe = env::current_exe()?;
    let mut serial = None;
    println!(
        "backend,workers,median_seconds,million_cells_per_second,speedup,max_error,integral_drift"
    );
    for (name, backend) in [
        ("thread", Backend::Threads),
        ("process", Backend::Processes(&exe)),
    ] {
        for k in (1..=workers).filter(|k| k.is_power_of_two() || *k == workers) {
            let mut times = Vec::with_capacity(repeats);
            let mut last = None;
            for _ in 0..repeats {
                let start = Instant::now();
                let out = solver.run(&field, steps as u32, k, backend)?;
                times.push(start.elapsed().as_secs_f64());
                last = Some(out);
            }
            let out = last.unwrap();
            times.sort_by(f64::total_cmp);
            let t = 0.5 * (times[repeats / 2] + times[(repeats - 1) / 2]);
            let speed = *serial.get_or_insert(t) / t;
            let throughput = n as f64 * n as f64 * steps as f64 / (t * 1e6);
            let mut error = 0_f64;
            for (x, y) in grid.iter_cells() {
                let (i, j) = (x as isize, y as isize);
                let expected = 1. + (field.value(i, j) - 1.) * exact;
                error = error.max((expected - out.value(i, j)).abs());
            }
            let drift = (field.volume_integral() - out.volume_integral()).abs();
            println!("{name},{k},{t:.6},{throughput:.2},{speed:.3},{error:.5e},{drift:.5e}");
        }
    }
    Ok(())
}
