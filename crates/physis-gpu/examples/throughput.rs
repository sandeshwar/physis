//! Measures stencil throughput, accuracy and conservation drift on the
//! preferred GPU adapter, for the plain `f32` path and the two-pass
//! double-single path.
//!
//! Run with `cargo run --release -p physis-gpu --example throughput`.

use std::error::Error;
use std::time::Instant;

use physis_gpu::{
    Boundary, Device, DsStencilSolver, Grid, StencilSolver, cpu_reference_with, max_relative_error,
    max_relative_error_f64, smooth_field,
};

const WIDTH: u32 = 512;
const HEIGHT: u32 = 512;
const ITERATIONS: u32 = 100;
const WARMUP: u32 = 5;
/// Steps used for the double-single accuracy check.
const DS_STEPS: u32 = 500;
/// Steps and bucket size for the conservation audit.
const AUDIT_STEPS: u32 = 5_000;
const AUDIT_BUCKET: u32 = 500;
const AUDIT_GRID: u32 = 256;

fn main() -> Result<(), Box<dyn Error>> {
    let device = Device::new()?;
    let info = device.info();
    let limits = device.limits();
    println!("physis-gpu stencil throughput benchmark");
    println!("  adapter:      {}", info.name);
    println!("  backend:      {}", info.backend);
    println!(
        "  grid:         {WIDTH}x{HEIGHT} cells, {ITERATIONS} iterations after {WARMUP} warm-up (halo included in buffer)"
    );
    println!(
        "  max storage binding: {} MiB, max buffer: {} MiB, max workgroups/axis: {}",
        limits.max_storage_buffer_binding_size / (1024 * 1024),
        limits.max_buffer_size / (1024 * 1024),
        limits.max_compute_workgroups_per_dimension
    );

    let grid = Grid::new(WIDTH, HEIGHT)?;
    let field = smooth_field(grid);

    // Plain f32 path.
    let mut solver = StencilSolver::new(&device, grid)?;
    solver.upload(&field)?;
    solver.step(WARMUP)?;
    let start = Instant::now();
    solver.step(ITERATIONS)?;
    let f32_elapsed = start.elapsed();
    let f32_throughput = throughput(grid, ITERATIONS, f32_elapsed.as_secs_f64());

    let gpu = solver.read()?;
    let reference = cpu_reference_with(&field, grid, WARMUP + ITERATIONS, Boundary::Dirichlet);
    let f32_relative = max_relative_error(&gpu, &reference, grid);
    println!("  plain f32 path");
    println!("    elapsed:      {:.6} s", f32_elapsed.as_secs_f64());
    println!("    throughput:   {f32_throughput:.3e} cells/second");
    println!(
        "    correctness:  max relative error vs f64 CPU reference after {} steps: {f32_relative:.3e}",
        WARMUP + ITERATIONS
    );

    // Double-single path, identical measurement protocol.
    let mut ds = DsStencilSolver::new(&device, grid, Boundary::Dirichlet)?;
    ds.upload_f32(&field)?;
    ds.step(WARMUP)?;
    let start = Instant::now();
    ds.step(ITERATIONS)?;
    let ds_elapsed = start.elapsed();
    let ds_throughput = throughput(grid, ITERATIONS, ds_elapsed.as_secs_f64());
    println!("  double-single path (two passes per step)");
    println!("    elapsed:      {:.6} s", ds_elapsed.as_secs_f64());
    println!("    throughput:   {ds_throughput:.3e} cells/second");
    println!(
        "    relative cost: {:.2}x the plain f32 path",
        ds_elapsed.as_secs_f64() / f32_elapsed.as_secs_f64()
    );

    let mut ds_precise = DsStencilSolver::new(&device, grid, Boundary::Dirichlet)?;
    ds_precise.upload_f32(&field)?;
    ds_precise.step(DS_STEPS)?;
    let precise = ds_precise.read_f64()?;
    let ds_reference = cpu_reference_with(&field, grid, DS_STEPS, Boundary::Dirichlet);
    let ds_relative = max_relative_error_f64(&precise, &ds_reference, grid);
    println!(
        "    correctness:  max relative error vs f64 CPU reference after {DS_STEPS} steps: {ds_relative:.3e}"
    );

    // Conservation audit: reflective halo, so any drift is arithmetic error.
    let audit_grid = Grid::new(AUDIT_GRID, AUDIT_GRID)?;
    let audit_field = smooth_field(audit_grid);
    let mut ds_audit = DsStencilSolver::new(&device, audit_grid, Boundary::Reflective)?;
    ds_audit.upload_f32(&audit_field)?;
    let start = Instant::now();
    let ds_report = ds_audit.run_audited(AUDIT_STEPS, AUDIT_BUCKET)?;
    let ds_audit_elapsed = start.elapsed();

    let mut f32_audit = StencilSolver::with_boundary(&device, audit_grid, Boundary::Reflective)?;
    f32_audit.upload(&audit_field)?;
    let f32_report = f32_audit.run_audited(AUDIT_STEPS, AUDIT_BUCKET)?;

    println!(
        "  conservation audit: {AUDIT_GRID}x{AUDIT_GRID}, {} steps, buckets of {AUDIT_BUCKET}, reflective halo",
        ds_report.steps
    );
    println!(
        "    initial sum {:.12}, final sum {:.12}",
        ds_report.initial, ds_report.final_total
    );
    println!(
        "    double-single drift: {:.3e} relative ({:.3} s)",
        ds_report.relative_drift,
        ds_audit_elapsed.as_secs_f64()
    );
    println!(
        "    plain f32 drift:     {:.3e} relative",
        f32_report.relative_drift
    );
    Ok(())
}

fn throughput(grid: Grid, iterations: u32, seconds: f64) -> f64 {
    grid.cells() as f64 * f64::from(iterations) / seconds
}
