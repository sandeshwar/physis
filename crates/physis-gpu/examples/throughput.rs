//! Measures stencil throughput on the preferred GPU adapter.
//!
//! Run with `cargo run --release -p physis-gpu --example throughput`.

use std::error::Error;
use std::time::Instant;

use physis_gpu::{Device, Grid, StencilSolver, cpu_reference, max_relative_error, smooth_field};

const WIDTH: u32 = 512;
const HEIGHT: u32 = 512;
const ITERATIONS: u32 = 100;
const WARMUP: u32 = 5;

fn main() -> Result<(), Box<dyn Error>> {
    let device = Device::new()?;
    let info = device.info();
    let limits = device.limits();
    println!("physis-gpu stencil throughput benchmark");
    println!("  adapter:      {}", info.name);
    println!("  backend:      {}", info.backend);
    println!(
        "  grid:         {WIDTH}x{HEIGHT} cells, {ITERATIONS} iterations (halo included in buffer)"
    );
    println!(
        "  max storage binding: {} MiB, max buffer: {} MiB, max workgroups/axis: {}",
        limits.max_storage_buffer_binding_size / (1024 * 1024),
        limits.max_buffer_size / (1024 * 1024),
        limits.max_compute_workgroups_per_dimension
    );

    let grid = Grid::new(WIDTH, HEIGHT)?;
    let field = smooth_field(grid);
    let mut solver = StencilSolver::new(&device, grid)?;
    solver.upload(&field)?;
    solver.step(WARMUP)?;

    let start = Instant::now();
    solver.step(ITERATIONS)?;
    let elapsed = start.elapsed();

    let cells = grid.cells() as f64 * f64::from(ITERATIONS);
    let cells_per_second = cells / elapsed.as_secs_f64();
    println!("  elapsed:      {:.6} s", elapsed.as_secs_f64());
    println!("  throughput:   {cells_per_second:.3e} cells/second");

    let gpu = solver.read()?;
    let reference = cpu_reference(&field, grid, WARMUP + ITERATIONS);
    let relative = max_relative_error(&gpu, &reference, grid);
    println!(
        "  correctness:  max relative error vs f64 CPU reference after {} steps: {relative:.3e}",
        WARMUP + ITERATIONS
    );
    Ok(())
}
