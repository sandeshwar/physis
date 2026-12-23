//! Measures the double-single flux-form transport solver: wall-clock
//! throughput, GPU-only time from timestamp queries, and the census-audited
//! conservation drift.
//!
//! ```text
//! cargo run --release -p physis-gpu --example transport_throughput -- \
//!     --nx 512 --ny 512 --steps 200 --repeat 3
//! cargo run --release -p physis-gpu --example transport_throughput -- \
//!     --nx 256 --ny 256 --steps 5000 --audit
//! ```
//!
//! The census mode mirrors `physis run --backend gpu`: the state is read back
//! every `steps / 8` steps (at least one) and the capacity-weighted energy is
//! accumulated in `f64`, exactly like `physis-cli`'s GPU lane.

use std::error::Error;
use std::time::Instant;

use physis_gpu::{Device, DsTransportSolver, Grid, TransportModel};

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu transport throughput benchmark");
    println!("  adapter:      {}", device.info().name);
    println!("  backend:      {}", device.info().backend);
    println!(
        "  grid:         {}x{} cells, {} steps, {} repeat(s)",
        options.nx, options.ny, options.steps, options.repeat
    );

    let grid = Grid::new(options.nx, options.ny)?;
    let (field, capacity, diffusivity) = hot_disk(grid);
    let mut model = TransportModel::new(
        1.0 / f64::from(options.nx),
        1.0 / f64::from(options.ny),
        options.velocity,
        capacity.clone(),
        diffusivity,
        0.5,
    );
    model.substep_threshold = 0.25;

    let initial = energy(&field, &capacity, grid, 1.0);
    let mut solver = DsTransportSolver::new(&device, grid, model)?;
    if let Some(batch) = options.batch {
        solver.set_batch_limit(batch);
    }
    solver.upload_state(&field)?;
    let dt = solver.stable_dt();
    let census = options
        .census
        .unwrap_or_else(|| (options.steps as usize).div_ceil(8).max(1))
        .max(1);
    println!(
        "  dt:           {dt:.6e} s, {} census readback(s) every {census} steps, fine/coarse cells {} / {}",
        (options.steps as usize).div_ceil(census),
        solver.fine_cells(),
        solver.coarse_cells()
    );

    let mut best = f64::INFINITY;
    for repeat in 0..options.repeat {
        solver.upload_state(&field)?;
        let start = Instant::now();
        let mut done = 0usize;
        let mut latest = Vec::new();
        while done < options.steps as usize {
            let chunk = census.min(options.steps as usize - done);
            for _ in 0..chunk {
                solver.step(dt)?;
            }
            done += chunk;
            latest = solver.read_f64()?;
        }
        let elapsed = start.elapsed().as_secs_f64();
        best = best.min(elapsed);
        let throughput = grid.cells() as f64 * f64::from(options.steps) / elapsed;
        let (inflow, outflow) = solver.boundary_totals();
        let final_energy = energy(&latest, &capacity, grid, 1.0);
        let drift = ((final_energy - initial) - (inflow - outflow)).abs()
            / initial.abs().max(f64::MIN_POSITIVE);
        println!(
            "  run {repeat}: wall {elapsed:.6} s, {throughput:.3e} cells/s, drift {drift:.3e}"
        );
        if let Some(gpu) = solver.gpu_timings() {
            println!(
                "    gpu:        {} steps in {:.6} s, {:.6} s/step, {:.3e} cells/s, host-device gap {:.3} ms/step",
                gpu.steps,
                gpu.seconds,
                gpu.seconds / f64::from(gpu.steps),
                grid.cells() as f64 * f64::from(gpu.steps) / gpu.seconds,
                (elapsed - gpu.seconds) * 1e3 / f64::from(gpu.steps),
            );
        } else {
            println!("    gpu:        timestamp queries unavailable on this adapter");
        }
    }
    println!("  best wall:    {best:.6} s");
    Ok(())
}

struct Options {
    nx: u32,
    ny: u32,
    steps: u32,
    repeat: u32,
    velocity: [f64; 2],
    batch: Option<u32>,
    census: Option<usize>,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            nx: 512,
            ny: 512,
            steps: 200,
            repeat: 3,
            velocity: [0.0, 0.0],
            batch: None,
            census: None,
        };
        let mut args = args.peekable();
        while let Some(flag) = args.next() {
            let mut value = || args.next().ok_or_else(|| format!("{flag} needs a value"));
            match flag.as_str() {
                "--nx" => {
                    options.nx = value()?.parse().map_err(|_| "bad --nx".to_owned())?;
                }
                "--ny" => {
                    options.ny = value()?.parse().map_err(|_| "bad --ny".to_owned())?;
                }
                "--steps" => {
                    options.steps = value()?.parse().map_err(|_| "bad --steps".to_owned())?;
                }
                "--repeat" => {
                    options.repeat = value()?.parse().map_err(|_| "bad --repeat".to_owned())?;
                }
                "--velocity" => {
                    let text = value()?;
                    let (ux, uy) = text
                        .split_once(',')
                        .ok_or_else(|| "--velocity needs ux,uy".to_owned())?;
                    options.velocity = [
                        ux.parse().map_err(|_| "bad --velocity".to_owned())?,
                        uy.parse().map_err(|_| "bad --velocity".to_owned())?,
                    ];
                }
                "--batch" => {
                    options.batch = Some(value()?.parse().map_err(|_| "bad --batch".to_owned())?);
                }
                "--census" => {
                    options.census = Some(value()?.parse().map_err(|_| "bad --census".to_owned())?);
                }
                other => return Err(format!("unknown option {other}")),
            }
        }
        Ok(options)
    }
}

/// A hot disk in a cooler medium: piecewise capacity and diffusivity so the
/// fine/coarse local-step split is exercised.
fn hot_disk(grid: Grid) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut field = vec![0.0; grid.len()];
    let mut capacity = vec![0.0; grid.len()];
    let mut diffusivity = vec![0.0; grid.len()];
    let cx = f64::from(grid.width()) * 0.5;
    let cy = f64::from(grid.height()) * 0.5;
    let radius = f64::from(grid.width()) * 0.125;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let dx = f64::from(x) - cx;
            let dy = f64::from(y) - cy;
            let disk = (dx * dx + dy * dy).sqrt() <= radius;
            field[index] = if disk { 400.0 } else { 300.0 };
            capacity[index] = if disk { 4.5e6 } else { 4.0e6 };
            diffusivity[index] = if disk { 1.0e-2 } else { 1.0e-3 };
        }
    }
    (field, capacity, diffusivity)
}

fn energy(field: &[f64], capacity: &[f64], grid: Grid, volume: f64) -> f64 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let value = capacity[grid.index(x, y)] * field[grid.index(x, y)] * volume;
            let total = sum + value;
            compensation += if sum.abs() >= value.abs() {
                (sum - total) + value
            } else {
                (value - total) + sum
            };
            sum = total;
        }
    }
    sum + compensation
}
