//! Measures the tiled double-single transport driver against the dense
//! double-single transport solver: wall-clock throughput on the same grid,
//! model and step count.
//!
//! ```text
//! cargo run --release -p physis-gpu --example tiled_transport_throughput -- \
//!     --nx 256 --ny 256 --steps 200 --repeat 3 --bricks 4 4
//! cargo run --release -p physis-gpu --example tiled_transport_throughput -- \
//!     --nx 512 --ny 512 --steps 100 --repeat 3 --bricks 4 4
//! ```
//!
//! The tiled driver issues two halo gathers plus the dense stage/coarse passes
//! per step, so its cost over the dense solver is the gather and the padding of
//! the brick windows (a four-cell halo on each side).

use std::error::Error;
use std::time::Instant;

use physis_gpu::{Device, DsTiledTransportSolver, DsTransportSolver, Grid, TransportModel};

fn main() -> Result<(), Box<dyn Error>> {
    let options = Options::parse(std::env::args().skip(1))?;
    let device = Device::new()?;
    println!("physis-gpu tiled transport throughput benchmark");
    println!("  adapter:      {}", device.info().name);
    println!("  backend:      {}", device.info().backend);
    println!(
        "  grid:         {}x{} cells, {}x{} bricks, {} steps, {} repeat(s)",
        options.nx, options.ny, options.bricks[0], options.bricks[1], options.steps, options.repeat
    );

    let grid = Grid::new(options.nx, options.ny)?;
    let (field, capacity, diffusivity) = hot_disk(grid);
    let mut model = TransportModel::new(
        1.0 / f64::from(options.nx),
        1.0 / f64::from(options.ny),
        options.velocity,
        capacity,
        diffusivity,
        0.5,
    );
    model.substep_threshold = 0.25;

    let mut dense = DsTransportSolver::new(&device, grid, model.clone())?;
    let mut tiled = DsTiledTransportSolver::new(&device, grid, options.bricks, model.clone())?;
    let dt = dense.stable_dt();
    println!(
        "  dt:           {dt:.6e} s, fine/coarse cells {} / {}, tiled dispatches/step {}",
        dense.fine_cells(),
        dense.coarse_cells(),
        tiled.dispatches_per_step()
    );

    let mut best_dense = f64::INFINITY;
    let mut best_tiled = f64::INFINITY;
    for repeat in 0..options.repeat {
        dense.upload_state(&field)?;
        tiled.upload_state(&field)?;
        let dense_elapsed = measure(&mut dense, dt, options.steps)?;
        let tiled_elapsed = measure(&mut tiled, dt, options.steps)?;
        best_dense = best_dense.min(dense_elapsed);
        best_tiled = best_tiled.min(tiled_elapsed);
        let cells = grid.cells() as f64 * f64::from(options.steps);
        println!(
            "  run {repeat}: dense {:.6} s ({:.3e} cells/s), tiled {:.6} s ({:.3e} cells/s), dense/tiled {:.2}x",
            dense_elapsed,
            cells / dense_elapsed,
            tiled_elapsed,
            cells / tiled_elapsed,
            dense_elapsed / tiled_elapsed
        );
    }
    let cells = grid.cells() as f64 * f64::from(options.steps);
    println!(
        "  best:         dense {:.6} s ({:.3e} cells/s), tiled {:.6} s ({:.3e} cells/s), dense/tiled {:.2}x",
        best_dense,
        cells / best_dense,
        best_tiled,
        cells / best_tiled,
        best_dense / best_tiled
    );
    Ok(())
}

fn measure<S>(solver: &mut S, dt: f64, steps: u32) -> Result<f64, Box<dyn Error>>
where
    S: BatchStepper,
{
    let start = Instant::now();
    for _ in 0..steps {
        solver.step_for_bench(dt)?;
    }
    solver.finish_bench()?;
    Ok(start.elapsed().as_secs_f64())
}

trait BatchStepper {
    fn step_for_bench(&mut self, dt: f64) -> Result<(), physis_gpu::GpuError>;
    fn finish_bench(&mut self) -> Result<(), physis_gpu::GpuError>;
}

impl BatchStepper for DsTransportSolver<'_> {
    fn step_for_bench(&mut self, dt: f64) -> Result<(), physis_gpu::GpuError> {
        self.step(dt).map(|_| ())
    }

    fn finish_bench(&mut self) -> Result<(), physis_gpu::GpuError> {
        self.read_f64().map(|_| ())
    }
}

impl BatchStepper for DsTiledTransportSolver<'_> {
    fn step_for_bench(&mut self, dt: f64) -> Result<(), physis_gpu::GpuError> {
        self.step(dt).map(|_| ())
    }

    fn finish_bench(&mut self) -> Result<(), physis_gpu::GpuError> {
        self.read_f64().map(|_| ())
    }
}

struct Options {
    nx: u32,
    ny: u32,
    steps: u32,
    repeat: u32,
    bricks: [u32; 2],
    velocity: [f64; 2],
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut options = Self {
            nx: 512,
            ny: 512,
            steps: 200,
            repeat: 3,
            bricks: [4, 4],
            velocity: [0.0, 0.0],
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
                "--bricks" => {
                    let bx = value()?.parse().map_err(|_| "bad --bricks".to_owned())?;
                    let by = value()?.parse().map_err(|_| "bad --bricks".to_owned())?;
                    options.bricks = [bx, by];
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
