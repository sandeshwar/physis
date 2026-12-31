//! Smoke tests for the double-single thermal transport kernels.
//!
//! These skip cleanly without an adapter. Accuracy against the CPU reference is
//! checked end to end by `physis run --backend gpu` (see the CLI acceptance
//! tests); here we assert the properties the kernels own directly: a closed
//! Neumann domain conserves the capacity-weighted sum, diffusion smooths a hot
//! spot, and a uniform field is left untouched.

use physis_gpu::{Device, DsTransportSolver, Grid, TransportModel};

/// One GPU test at a time: the Metal driver drops map callbacks when several
/// command streams wait on it at once, so tests share a lock rather than race.
fn device_or_skip(test: &str) -> Option<(Device, std::sync::MutexGuard<'static, ()>)> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    match Device::new() {
        Ok(device) => Some((device, guard)),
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
    let Some((device, _guard)) = device_or_skip("closed_domain_conserves_the_weighted_sum") else {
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
    let Some((device, _guard)) = device_or_skip("diffusion_smooths_a_hot_spot_without_overshoot")
    else {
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
    let Some((device, _guard)) = device_or_skip("a_uniform_field_is_untouched") else {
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

/// Haloed smooth field for the CPU agreement check.
fn smooth(grid: Grid) -> Vec<f64> {
    let mut field = vec![0.0; grid.len()];
    let nx = f64::from(grid.width());
    let ny = f64::from(grid.height());
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let fx = f64::from(x) / nx;
            let fy = f64::from(y) / ny;
            field[grid.index(x, y)] = 300.0
                + 20.0 * (std::f64::consts::PI * fx).sin() * (std::f64::consts::PI * fy).cos();
        }
    }
    field
}

/// Straightforward `f64` transcription of the device's two-level local step.
///
/// It mirrors `transport_stage.wgsl` (fluxes + masked fine update),
/// `transport_coarse.wgsl` (averaged coarse update) and the combine step, in
/// the same operation order, so the comparison isolates double-single rounding.
/// A moving fluid takes one Heun step in every cell instead.
fn cpu_step(
    state: &[f64],
    grid: Grid,
    capacity: &[f64],
    diffusivity: &[f64],
    velocity: [f64; 2],
    requested: f64,
    substep_threshold: f64,
) -> Vec<f64> {
    let nx = grid.width() as isize;
    let ny = grid.height() as isize;
    // The device receives the spacing and velocity as `f32`; round the same
    // inputs here so the comparison isolates the double-single arithmetic.
    let inv_dx = f64::from((1.0 / (1.0 / f64::from(grid.width()))) as f32);
    let inv_dy = f64::from((1.0 / (1.0 / f64::from(grid.height()))) as f32);
    let velocity = [f64::from(velocity[0] as f32), f64::from(velocity[1] as f32)];
    let cap_at = |x: isize, y: isize| -> f64 {
        capacity[grid.index(x.clamp(0, nx - 1) as u32, y.clamp(0, ny - 1) as u32)]
    };
    let k_at = |x: isize, y: isize| -> f64 {
        let index = grid.index(x.clamp(0, nx - 1) as u32, y.clamp(0, ny - 1) as u32);
        capacity[index] * diffusivity[index]
    };
    let rate = |x: isize, y: isize| -> f64 {
        let index = grid.index(x as u32, y as u32);
        let advective = 2.0 * velocity[0].abs() * inv_dx + 2.0 * velocity[1].abs() * inv_dy;
        advective + 2.0 * diffusivity[index] * (inv_dx * inv_dx + inv_dy * inv_dy)
    };
    let mut max_rate = 0.0_f64;
    for y in 0..ny {
        for x in 0..nx {
            max_rate = max_rate.max(rate(x, y));
        }
    }
    let coarse_dt = f64::from(requested.min(0.5 / max_rate) as f32);
    let moving = velocity != [0.0, 0.0];
    let fine_dt = if moving { coarse_dt } else { 0.5 * coarse_dt };
    let mut fine = vec![false; grid.len()];
    for y in 0..ny {
        for x in 0..nx {
            let is_fine = rate(x, y) * (0.5 / max_rate) >= substep_threshold;
            fine[grid.index(x as u32, y as u32)] = is_fine || moving;
        }
    }
    let harmonic = |a: f64, b: f64| -> f64 {
        if a + b <= 0.0 {
            0.0
        } else {
            2.0 * a * b / (a + b)
        }
    };
    let fluxes = |field: &[f64]| -> (Vec<f64>, Vec<f64>) {
        let f_at = |x: isize, y: isize| -> f64 {
            field[grid.index(x.clamp(0, nx - 1) as u32, y.clamp(0, ny - 1) as u32)]
        };
        let mut fx = vec![0.0; (nx as usize + 1) * ny as usize];
        let mut fy = vec![0.0; nx as usize * (ny as usize + 1)];
        for j in 0..ny {
            for i in 0..=nx {
                let speed = velocity[0];
                let direction = if speed >= 0.0 { -1 } else { 1 };
                let upstream = if speed >= 0.0 { i - 1 } else { i };
                let phi = 1.5 * f_at(upstream, j) - 0.5 * f_at(upstream + direction, j);
                let advective = phi * speed * cap_at(upstream, j);
                let gradient = (f_at(i, j) - f_at(i - 1, j)) * inv_dx;
                let face_k = harmonic(k_at(i - 1, j), k_at(i, j));
                fx[j as usize * (nx as usize + 1) + i as usize] = advective - face_k * gradient;
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let speed = velocity[1];
                let direction = if speed >= 0.0 { -1 } else { 1 };
                let upstream = if speed >= 0.0 { j - 1 } else { j };
                let phi = 1.5 * f_at(i, upstream) - 0.5 * f_at(i, upstream + direction);
                let advective = phi * speed * cap_at(i, upstream);
                let gradient = (f_at(i, j) - f_at(i, j - 1)) * inv_dy;
                let face_k = harmonic(k_at(i, j - 1), k_at(i, j));
                fy[j as usize * nx as usize + i as usize] = advective - face_k * gradient;
            }
        }
        (fx, fy)
    };
    let update = |field: &[f64], fx: &[f64], fy: &[f64], dt: f64, fine_only: bool| -> Vec<f64> {
        let mut out = field.to_vec();
        for j in 0..ny {
            for i in 0..nx {
                let index = grid.index(i as u32, j as u32);
                if fine[index] != fine_only {
                    continue;
                }
                let fx_index = j as usize * (nx as usize + 1);
                let fy_index = j as usize * nx as usize;
                let divergence = (fx[fx_index + i as usize + 1] - fx[fx_index + i as usize])
                    * inv_dx
                    + (fy[fy_index + nx as usize + i as usize] - fy[fy_index + i as usize])
                        * inv_dy;
                out[index] = field[index] - dt * divergence / capacity[index];
            }
        }
        out
    };

    let (first_x, first_y) = fluxes(state);
    let fine_first = update(state, &first_x, &first_y, fine_dt, true);
    let (second_x, second_y) = fluxes(&fine_first);
    let fine_second = update(&fine_first, &second_x, &second_y, fine_dt, true);

    let mut out = fine_second.clone();
    for j in 0..ny {
        for i in 0..nx {
            let index = grid.index(i as u32, j as u32);
            if fine[index] && !moving {
                continue;
            }
            let fx_index = j as usize * (nx as usize + 1);
            let fy_index = j as usize * nx as usize;
            let average = |first: &[f64], second: &[f64], at: usize| -> f64 {
                0.5 * (first[at] + second[at])
            };
            let divergence = (average(&first_x, &second_x, fx_index + i as usize + 1)
                - average(&first_x, &second_x, fx_index + i as usize))
                * inv_dx
                + (average(&first_y, &second_y, fy_index + nx as usize + i as usize)
                    - average(&first_y, &second_y, fy_index + i as usize))
                    * inv_dy;
            out[index] = state[index] - coarse_dt * divergence / capacity[index];
        }
    }
    out
}

fn max_relative(gpu: &[f64], cpu: &[f64], grid: Grid) -> f64 {
    let mut worst = 0.0_f64;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let scale = cpu[index].abs().max(1.0);
            worst = worst.max((gpu[index] - cpu[index]).abs() / scale);
        }
    }
    worst
}

#[test]
fn device_matches_the_f64_reference_after_500_steps() {
    let Some((device, _guard)) = device_or_skip("device_matches_the_f64_reference_after_500_steps")
    else {
        return;
    };
    let grid = Grid::new(48, 48).expect("grid");
    let field = smooth(grid);
    let capacity = vec![4.0e6; grid.len()];
    let diffusivity = vec![1.0e-3; grid.len()];
    let model = TransportModel::new(
        1.0 / f64::from(grid.width()),
        1.0 / f64::from(grid.height()),
        [0.1, -0.05],
        capacity.clone(),
        diffusivity.clone(),
        0.5,
    );
    let mut solver = DsTransportSolver::new(&device, grid, model.clone()).expect("solver");
    let dt = f64::from(solver.stable_dt() as f32) * (1.0 - 1.0e-6);
    solver.upload_state(&field).expect("upload");
    let mut reference = field.clone();
    for _ in 0..500 {
        solver.step(dt).expect("step");
        reference = cpu_step(
            &reference,
            grid,
            &capacity,
            &diffusivity,
            [0.1, -0.05],
            dt,
            model.substep_threshold,
        );
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, grid);
    println!("500-step double-single vs f64 reference: {error:.3e}");
    assert!(error < 1.0e-9, "double-single drifted to {error:.3e}");
}

#[test]
fn mixed_buckets_match_the_f64_reference() {
    let Some((device, _guard)) = device_or_skip("mixed_buckets_match_the_f64_reference") else {
        return;
    };
    let grid = Grid::new(32, 32).expect("grid");
    let mut field = vec![0.0; grid.len()];
    let mut diffusivity = vec![1.0e-3; grid.len()];
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            field[index] = 300.0 + 40.0 * (f64::from(x) * 0.4).sin() * (f64::from(y) * 0.3).cos();
            if (10..22).contains(&x) && (10..22).contains(&y) {
                diffusivity[index] = 1.0e-2;
            }
        }
    }
    let capacity = vec![1.0; grid.len()];
    let mut model = TransportModel::new(
        1.0 / f64::from(grid.width()),
        1.0 / f64::from(grid.height()),
        [0.0, 0.0],
        capacity.clone(),
        diffusivity.clone(),
        0.5,
    );
    model.substep_threshold = 0.25;

    let mut solver = DsTransportSolver::new(&device, grid, model.clone()).expect("solver");
    assert!(solver.fine_cells() > 0, "test needs a fine bucket");
    assert!(solver.coarse_cells() > 0, "test needs a coarse bucket");
    let dt = f64::from(solver.stable_dt() as f32) * (1.0 - 1.0e-6);
    solver.upload_state(&field).expect("upload");

    let mut reference = field.clone();
    for _ in 0..200 {
        solver.step(dt).expect("step");
        reference = cpu_step(
            &reference,
            grid,
            &capacity,
            &diffusivity,
            [0.0, 0.0],
            dt,
            model.substep_threshold,
        );
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, grid);
    println!(
        "200-step mixed-bucket double-single vs f64 reference: {error:.3e} \
         ({} fine / {} coarse)",
        solver.fine_cells(),
        solver.coarse_cells()
    );
    assert!(error < 1.0e-8, "mixed double-single drifted to {error:.3e}");
}

#[test]
fn batching_does_not_move_the_conserved_energy() {
    let Some((device, _guard)) = device_or_skip("batching_does_not_move_the_conserved_energy")
    else {
        return;
    };
    let grid = Grid::new(24, 24).expect("grid");
    let field = hot_spot(grid);
    let capacity = vec![1.0; grid.len()];
    let steps = 1_000;

    let batched_drift = {
        let mut batched =
            DsTransportSolver::new(&device, grid, model(grid, [0.0, 0.0], 1.0e-2)).expect("solver");
        batched.upload_state(&field).expect("upload");
        audited_drift(&mut batched, grid, &capacity, steps)
    };

    let mut unbatched =
        DsTransportSolver::new(&device, grid, model(grid, [0.0, 0.0], 1.0e-2)).expect("solver");
    unbatched.set_batch_limit(1);
    unbatched.upload_state(&field).expect("upload");
    let unbatched_drift = audited_drift(&mut unbatched, grid, &capacity, steps);

    println!(
        "conserved-energy drift: batched {batched_drift:.3e}, unbatched {unbatched_drift:.3e}"
    );
    assert!(
        (batched_drift - unbatched_drift).abs() <= 1.0e-15 + batched_drift.abs() * 1.0e-2,
        "batching moved the audit: {batched_drift:.3e} vs {unbatched_drift:.3e}"
    );
}

/// Census-style audit: read the field back every `run / 8` steps and compare
/// the capacity-weighted energy with the initial value.
fn audited_drift(
    solver: &mut DsTransportSolver<'_>,
    grid: Grid,
    capacity: &[f64],
    steps: u32,
) -> f64 {
    let initial = weighted_energy(&solver.read_f64().expect("read"), capacity, grid);
    let bucket = steps.div_ceil(8).max(1) as usize;
    let mut done = 0usize;
    while done < steps as usize {
        let chunk = bucket.min(steps as usize - done);
        for _ in 0..chunk {
            solver.step(solver.stable_dt()).expect("step");
        }
        done += chunk;
        solver.read_f64().expect("read");
    }
    let (inflow, outflow) = solver.boundary_totals();
    let final_total = weighted_energy(&solver.read_f64().expect("read"), capacity, grid);
    (final_total - initial - (inflow - outflow)).abs() / initial.abs()
}

fn weighted_energy(field: &[f64], capacity: &[f64], grid: Grid) -> f64 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let index = grid.index(x, y);
            let value = capacity[index] * field[index];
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
