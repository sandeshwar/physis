//! Agreement tests for the coupled (staggered-velocity) thermal step.
//!
//! The GPU step is compared directly with `physis-discir`'s coupled thermal
//! model: `IncompressibleFlow::thermal_model` (minmod-limited second-order
//! upwind, Heun, harmonic conductivity, Neumann walls) on the same
//! piecewise-capacity, piecewise-diffusivity grid with an immersed body, plus a
//! smooth no-body field. The tests skip cleanly when no GPU adapter is
//! available.

use physis_discir::flow::{FlowConfig, IncompressibleFlow};
use physis_discir::{
    AdvectionDiffusion, CflControl, FaceVector2D, Grid2D, Location, Region, Scalar2D,
};
use physis_gpu::{CoupledModel, Device, DsTransportSolver, Grid};

const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const SPEED: f64 = 0.1;
const AMBIENT: f64 = 293.0;

/// One GPU test at a time: the Metal driver drops map callbacks when several
/// command streams wait on it at once.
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

struct Fixture {
    grid: Grid2D,
    gpu_grid: Grid,
    capacity: Scalar2D,
    diffusivity: Scalar2D,
    velocity: FaceVector2D,
    temperature: Scalar2D,
    vx_flat: Vec<f64>,
    vy_flat: Vec<f64>,
    capacity_gpu: Vec<f64>,
    diffusivity_gpu: Vec<f64>,
    temperature_gpu: Vec<f64>,
    body_mask: Vec<bool>,
}

fn fixture(nx: u32) -> Fixture {
    let grid = Grid2D::square(1.0, nx as usize).expect("cpu grid");
    let gpu_grid = Grid::new(nx, nx).expect("gpu grid");
    let nxu = nx as usize;
    let dx = grid.dx();
    let dy = grid.dy();
    let body = Region::disk(&grid, [0.5, 0.5], 0.14);

    let mut capacity = Scalar2D::constant(grid.clone(), Location::Cell, FLUID_CAPACITY);
    let mut diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, FLUID_DIFFUSIVITY);
    let mut body_mask = vec![false; nxu * nxu];
    for y in 0..nxu {
        for x in 0..nxu {
            if body.contains(x, y) {
                body_mask[y * nxu + x] = true;
                capacity.set_value(x, y, SOLID_CAPACITY);
                diffusivity.set_value(x, y, SOLID_DIFFUSIVITY);
            }
        }
    }

    // A divergence-free Taylor-Green velocity that vanishes on the walls, then
    // zeroed on every face touching the body (the penalized body faces).
    let mut ux = Scalar2D::x_face(grid.clone());
    let mut vy = Scalar2D::y_face(grid.clone());
    let mut vx_flat = vec![0.0; (nxu + 1) * nxu];
    let mut vy_flat = vec![0.0; nxu * (nxu + 1)];
    for j in 0..nxu {
        for i in 0..=nxu {
            let x = i as f64 * dx;
            let y = (j as f64 + 0.5) * dy;
            let value = SPEED * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos();
            let west = i > 0 && body.contains(i - 1, j);
            let east = i < nxu && body.contains(i, j);
            let value = if west || east { 0.0 } else { value };
            ux.set(i, j, [value]);
            vx_flat[j * (nxu + 1) + i] = value;
        }
    }
    for j in 0..=nxu {
        for i in 0..nxu {
            let x = (i as f64 + 0.5) * dx;
            let y = j as f64 * dy;
            let value =
                -SPEED * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin();
            let south = j > 0 && body.contains(i, j - 1);
            let north = j < nxu && body.contains(i, j);
            let value = if south || north { 0.0 } else { value };
            vy.set(i, j, [value]);
            vy_flat[j * nxu + i] = value;
        }
    }
    let velocity = FaceVector2D { x: ux, y: vy };

    let mut temperature = Scalar2D::cell(grid.clone());
    let mut temperature_gpu = vec![0.0; gpu_grid.len()];
    for y in 0..nxu {
        for x in 0..nxu {
            let cx = (x as f64 + 0.5) * dx - 0.5;
            let cy = (y as f64 + 0.5) * dy - 0.5;
            let bump = 250.0 * (-(cx * cx + cy * cy) / 0.02).exp();
            let wave = 5.0
                * (2.0 * std::f64::consts::PI * x as f64 / nx as f64).sin()
                * (2.0 * std::f64::consts::PI * y as f64 / nx as f64).cos();
            let value = AMBIENT + bump + wave;
            temperature.set_value(x, y, value);
            temperature_gpu[gpu_grid.index(x as u32, y as u32)] = value;
        }
    }

    let mut capacity_gpu = vec![0.0; gpu_grid.len()];
    let mut diffusivity_gpu = vec![0.0; gpu_grid.len()];
    for y in 0..nxu {
        for x in 0..nxu {
            let index = gpu_grid.index(x as u32, y as u32);
            capacity_gpu[index] = capacity.value(x as isize, y as isize);
            diffusivity_gpu[index] = diffusivity.value(x as isize, y as isize);
        }
    }

    Fixture {
        grid,
        gpu_grid,
        capacity,
        diffusivity,
        velocity,
        temperature,
        vx_flat,
        vy_flat,
        capacity_gpu,
        diffusivity_gpu,
        temperature_gpu,
        body_mask,
    }
}

/// A smooth, body-free field: uniform capacity/diffusivity, a divergence-free
/// Taylor-Green velocity and a smooth temperature profile.
fn smooth_fixture(nx: u32) -> Fixture {
    let grid = Grid2D::square(1.0, nx as usize).expect("cpu grid");
    let gpu_grid = Grid::new(nx, nx).expect("gpu grid");
    let nxu = nx as usize;
    let dx = grid.dx();
    let dy = grid.dy();

    let capacity = Scalar2D::constant(grid.clone(), Location::Cell, FLUID_CAPACITY);
    let diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, FLUID_DIFFUSIVITY);

    let mut ux = Scalar2D::x_face(grid.clone());
    let mut vy = Scalar2D::y_face(grid.clone());
    let mut vx_flat = vec![0.0; (nxu + 1) * nxu];
    let mut vy_flat = vec![0.0; nxu * (nxu + 1)];
    for j in 0..nxu {
        for i in 0..=nxu {
            let x = i as f64 * dx;
            let y = (j as f64 + 0.5) * dy;
            let value = SPEED * (std::f64::consts::PI * x).sin() * (std::f64::consts::PI * y).cos();
            ux.set(i, j, [value]);
            vx_flat[j * (nxu + 1) + i] = value;
        }
    }
    for j in 0..=nxu {
        for i in 0..nxu {
            let x = (i as f64 + 0.5) * dx;
            let y = j as f64 * dy;
            let value =
                -SPEED * (std::f64::consts::PI * x).cos() * (std::f64::consts::PI * y).sin();
            vy.set(i, j, [value]);
            vy_flat[j * nxu + i] = value;
        }
    }
    let velocity = FaceVector2D { x: ux, y: vy };

    let mut temperature = Scalar2D::cell(grid.clone());
    let mut temperature_gpu = vec![0.0; gpu_grid.len()];
    for y in 0..nxu {
        for x in 0..nxu {
            let cx = (x as f64 + 0.5) * dx;
            let cy = (y as f64 + 0.5) * dy;
            let value = AMBIENT
                + 40.0 * (std::f64::consts::PI * cx).sin() * (std::f64::consts::PI * cy).sin()
                + 5.0 * (2.0 * std::f64::consts::PI * cx).cos();
            temperature.set_value(x, y, value);
            temperature_gpu[gpu_grid.index(x as u32, y as u32)] = value;
        }
    }

    let mut capacity_gpu = vec![0.0; gpu_grid.len()];
    let mut diffusivity_gpu = vec![0.0; gpu_grid.len()];
    for y in 0..nxu {
        for x in 0..nxu {
            let index = gpu_grid.index(x as u32, y as u32);
            capacity_gpu[index] = capacity.value(x as isize, y as isize);
            diffusivity_gpu[index] = diffusivity.value(x as isize, y as isize);
        }
    }

    Fixture {
        grid,
        gpu_grid,
        capacity,
        diffusivity,
        velocity,
        temperature,
        vx_flat,
        vy_flat,
        capacity_gpu,
        diffusivity_gpu,
        temperature_gpu,
        body_mask: vec![false; nxu * nxu],
    }
}

/// Builds the CPU coupled model through `IncompressibleFlow::thermal_model`.
fn cpu_model(fixture: &Fixture) -> AdvectionDiffusion {
    let mut flow =
        IncompressibleFlow::new(fixture.grid.clone(), FlowConfig::new(1.0e-6)).expect("flow");
    flow.set_velocity(fixture.velocity.clone());
    let model = flow.thermal_model(&fixture.capacity, &fixture.diffusivity);
    assert_eq!(
        model.scheme,
        physis_discir::AdvectionScheme::LimitedSecondOrderUpwind
    );
    assert_eq!(model.time, physis_discir::TimeScheme::Heun);
    model
}

fn gpu_solver<'a>(fixture: &Fixture, device: &'a Device) -> DsTransportSolver<'a> {
    let model = CoupledModel::new(
        fixture.grid.dx(),
        fixture.grid.dy(),
        fixture.vx_flat.clone(),
        fixture.vy_flat.clone(),
        fixture.capacity_gpu.clone(),
        fixture.diffusivity_gpu.clone(),
        0.5,
    )
    .with_body(fixture.body_mask.clone());
    DsTransportSolver::new_coupled(device, fixture.gpu_grid, model).expect("coupled solver")
}

fn max_relative(gpu: &[f64], cpu: &Scalar2D, fixture: &Fixture) -> f64 {
    let mut worst = 0.0_f64;
    for y in 0..fixture.grid.ny() {
        for x in 0..fixture.grid.nx() {
            let reference = cpu.value(x as isize, y as isize);
            let value = gpu[fixture.gpu_grid.index(x as u32, y as u32)];
            worst = worst.max((value - reference).abs() / reference.abs().max(1.0));
        }
    }
    worst
}

fn weighted_energy(field: &[f64], fixture: &Fixture) -> f64 {
    let mut sum = 0.0;
    let mut compensation = 0.0;
    for y in 0..fixture.grid.ny() {
        for x in 0..fixture.grid.nx() {
            let index = fixture.gpu_grid.index(x as u32, y as u32);
            let value = fixture.capacity_gpu[index] * field[index];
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

#[test]
fn coupled_step_matches_the_cpu_thermal_model_on_a_smooth_field() {
    let Some((device, _guard)) =
        device_or_skip("coupled_step_matches_the_cpu_thermal_model_on_a_smooth_field")
    else {
        return;
    };
    let fixture = smooth_fixture(32);
    let model = cpu_model(&fixture);
    let mut solver = gpu_solver(&fixture, &device);
    solver
        .upload_state(&fixture.temperature_gpu)
        .expect("upload");

    let thermal_stable = CflControl::new(0.5)
        .stable_dt(&model)
        .expect("thermal stability limit");
    let dt = thermal_stable * (1.0 - 1.0e-6);
    let mut reference = fixture.temperature.clone();
    for _ in 0..50 {
        solver.step(dt).expect("step");
        reference = reference.advance(&model, dt).expect("cpu step").state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    println!("smooth 50-step coupled GPU vs CPU max relative difference: {error:.3e}");
    assert!(
        error < 1.0e-9,
        "smooth coupled step differed by {error:.3e}"
    );
}

#[test]
fn coupled_step_matches_the_cpu_thermal_model_after_50_steps() {
    let Some((device, _guard)) =
        device_or_skip("coupled_step_matches_the_cpu_thermal_model_after_50_steps")
    else {
        return;
    };
    let fixture = fixture(32);
    let model = cpu_model(&fixture);
    let mut solver = gpu_solver(&fixture, &device);
    solver
        .upload_state(&fixture.temperature_gpu)
        .expect("upload");

    let thermal_stable = CflControl::new(0.5)
        .stable_dt(&model)
        .expect("thermal stability limit");
    let stable_error = (solver.stable_dt() - thermal_stable).abs() / thermal_stable;
    println!(
        "coupled stable dt: gpu {:.6e}, cpu {:.6e} ({stable_error:.3e})",
        solver.stable_dt(),
        thermal_stable
    );
    assert!(
        stable_error < 1.0e-12,
        "stable dt differs by {stable_error:.3e}"
    );

    let dt = thermal_stable * (1.0 - 1.0e-6);
    let mut reference = fixture.temperature.clone();
    for _ in 0..50 {
        solver.step(dt).expect("step");
        reference = reference.advance(&model, dt).expect("cpu step").state;
    }
    let out = solver.read_f64().expect("read");
    let error = max_relative(&out, &reference, &fixture);
    println!("50-step coupled GPU vs CPU max relative difference: {error:.3e}");
    assert!(error < 1.0e-9, "coupled step differed by {error:.3e}");
}

#[test]
fn reuploading_the_velocity_does_not_move_the_step() {
    let Some((device, _guard)) = device_or_skip("reuploading_the_velocity_does_not_move_the_step")
    else {
        return;
    };
    let fixture = fixture(24);
    let model = cpu_model(&fixture);
    let dt = CflControl::new(0.5)
        .stable_dt(&model)
        .expect("thermal stability limit");

    // More velocity updates than the timestamp pool can hold.
    let steps = 10;
    let mut plain = gpu_solver(&fixture, &device);
    plain
        .upload_state(&fixture.temperature_gpu)
        .expect("upload");
    for _ in 0..steps {
        plain.step(dt).expect("step");
    }
    let expected = plain.read_f64().expect("read");

    let mut reuploaded = gpu_solver(&fixture, &device);
    reuploaded
        .upload_state(&fixture.temperature_gpu)
        .expect("upload");
    for _ in 0..steps {
        reuploaded.step(dt).expect("step");
        // Re-uploading the same velocity must preserve the thermal state,
        // boundary ledger and the timing samples of every submitted batch.
        reuploaded
            .update_velocity(&fixture.vx_flat, &fixture.vy_flat)
            .expect("velocity");
    }
    let actual = reuploaded.read_f64().expect("read");
    if reuploaded.timestamps_enabled() {
        assert_eq!(reuploaded.gpu_timings().expect("timings").steps, steps);
    }
    assert_eq!(reuploaded.boundary_totals(), plain.boundary_totals());

    let stable = reuploaded.stable_dt();
    let too_fast = vec![f64::MAX; fixture.vx_flat.len()];
    assert!(
        reuploaded
            .update_velocity(&too_fast, &fixture.vy_flat)
            .is_err()
    );
    assert_eq!(reuploaded.stable_dt(), stable);

    let mut error = 0.0_f64;
    for y in 0..fixture.grid.ny() {
        for x in 0..fixture.grid.nx() {
            let index = fixture.gpu_grid.index(x as u32, y as u32);
            let scale = expected[index].abs().max(1.0);
            error = error.max((actual[index] - expected[index]).abs() / scale);
        }
    }
    println!("update_velocity re-upload difference: {error:.3e}");
    assert!(
        error == 0.0,
        "re-uploading the velocity moved the state by {error:.3e}"
    );
}

#[test]
fn coupled_energy_drift_stays_below_threshold_over_500_steps() {
    let Some((device, _guard)) =
        device_or_skip("coupled_energy_drift_stays_below_threshold_over_500_steps")
    else {
        return;
    };
    let fixture = fixture(32);
    let model = cpu_model(&fixture);
    let mut solver = gpu_solver(&fixture, &device);
    solver
        .upload_state(&fixture.temperature_gpu)
        .expect("upload");
    let dt = CflControl::new(0.5)
        .stable_dt(&model)
        .expect("thermal stability limit");

    let initial = weighted_energy(&solver.read_f64().expect("read"), &fixture);
    let steps: usize = 500;
    let bucket = steps.div_ceil(8);
    let mut done = 0;
    while done < steps {
        let chunk = bucket.min(steps - done);
        for _ in 0..chunk {
            solver.step(dt).expect("step");
        }
        done += chunk;
        solver.read_f64().expect("read");
    }
    let (inflow, outflow) = solver.boundary_totals();
    let final_total = weighted_energy(&solver.read_f64().expect("read"), &fixture);
    let drift = ((final_total - initial) - (inflow - outflow)).abs() / initial.abs();
    println!("500-step coupled energy drift: {drift:.3e}");
    assert!(drift < 1.0e-12, "coupled energy drifted by {drift:.3e}");
}
