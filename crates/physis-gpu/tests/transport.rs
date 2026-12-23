//! Smoke tests for the double-single thermal transport kernels.
//!
//! These skip cleanly without an adapter. Accuracy against the CPU reference is
//! checked end to end by `physis run --backend gpu` (see the CLI acceptance
//! tests); here we assert the properties the kernels own directly: a closed
//! Neumann domain conserves the capacity-weighted sum, diffusion smooths a hot
//! spot, and a uniform field is left untouched.

use physis_gpu::{Device, DsTransportSolver, Grid, TransportModel};

fn device_or_skip(test: &str) -> Option<Device> {
    match Device::new() {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("skipping {test}: no usable GPU adapter ({err})");
            None
        }
    }
}

fn hot_spot(grid: Grid) -> Vec<f64> {
    let mut field = vec![0.0; grid.len()];
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let hot = (12..20).contains(&x) && (12..20).contains(&y);
            field[grid.index(x, y)] = if hot { 400.0 } else { 300.0 };
        }
    }
    field
}

fn total(field: &[f64], grid: Grid) -> f64 {
    let mut sum = 0.0;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            sum += field[grid.index(x, y)];
        }
    }
    sum
}

fn model(grid: Grid, velocity: [f64; 2], diffusivity: f64) -> TransportModel {
    TransportModel::new(
        1.0 / f64::from(grid.width()),
        1.0 / f64::from(grid.height()),
        velocity,
        vec![1.0; grid.len()],
        vec![diffusivity; grid.len()],
        0.5,
    )
}

fn interior_extrema(field: &[f64], grid: Grid) -> (f64, f64) {
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let value = field[grid.index(x, y)];
            low = low.min(value);
            high = high.max(value);
        }
    }
    (low, high)
}

#[test]
fn closed_domain_conserves_the_weighted_sum() {
    let Some(device) = device_or_skip("closed_domain_conserves_the_weighted_sum") else {
        return;
    };
    let grid = Grid::new(32, 32).expect("grid");
    let field = hot_spot(grid);
    let initial = total(&field, grid);

    let mut solver =
        DsTransportSolver::new(&device, grid, model(grid, [0.0, 0.0], 1.0e-3)).expect("solver");
    solver.upload_state(&field).expect("upload");
    for _ in 0..20 {
        solver.step(0.001).expect("step");
    }
    let out = solver.read_f64().expect("read");
    let (inflow, outflow) = solver.boundary_totals();
    let drift = ((total(&out, grid) - initial) - (inflow - outflow)).abs() / initial.abs();
    println!("conserved drift: {drift:.3e}, boundary in/out: {inflow:.3e}/{outflow:.3e}");
    assert!(drift < 1.0e-12, "closed domain drifted by {drift:.3e}");
}

#[test]
fn diffusion_smooths_a_hot_spot_without_overshoot() {
    let Some(device) = device_or_skip("diffusion_smooths_a_hot_spot_without_overshoot") else {
        return;
    };
    let grid = Grid::new(32, 32).expect("grid");
    let field = hot_spot(grid);

    let mut solver =
        DsTransportSolver::new(&device, grid, model(grid, [0.0, 0.0], 1.0e-2)).expect("solver");
    solver.upload_state(&field).expect("upload");
    for _ in 0..100 {
        solver.step(0.01).expect("step");
    }
    let out = solver.read_f64().expect("read");
    let (low, peak) = interior_extrema(&out, grid);
    println!("peak: {peak}, low: {low}");
    assert!(peak < 390.0, "peak grew to {peak}");
    assert!(low > 300.0, "minimum fell to {low}");
    assert!(out.iter().all(|value| value.is_finite()));
}

#[test]
fn a_uniform_field_is_untouched() {
    let Some(device) = device_or_skip("a_uniform_field_is_untouched") else {
        return;
    };
    let grid = Grid::new(16, 16).expect("grid");
    let field = vec![293.15; grid.len()];
    let mut solver =
        DsTransportSolver::new(&device, grid, model(grid, [0.0, 0.0], 1.0e-3)).expect("solver");
    solver.upload_state(&field).expect("upload");
    solver.step(0.01).expect("step");
    let out = solver.read_f64().expect("read");
    let worst = out
        .iter()
        .enumerate()
        .filter(|(index, _)| {
            let x = (*index % grid.stride() as usize) as isize;
            let y = (*index / grid.stride() as usize) as isize;
            x >= 1 && y >= 1 && x <= grid.width() as isize && y <= grid.height() as isize
        })
        .map(|(_, value)| (value - 293.15).abs())
        .fold(0.0_f64, f64::max);
    println!("worst uniform-field change: {worst:.3e}");
    assert!(worst < 1.0e-10, "a uniform field moved by {worst:.3e}");
}
