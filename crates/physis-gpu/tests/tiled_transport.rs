//! Agreement tests for the tiled double-single transport solver.
//!
//! The tiled solver runs the dense stage and coarse kernels over a packed brick
//! layout with a device-side halo gather. These tests check the two references
//! the decomposition has to preserve:
//!
//! * the dense GPU solver, bit for bit, on a mixed-bucket advection–diffusion
//!   fixture (the halo gather must reproduce the dense Neumann clamp exactly);
//! * `physis_discir::tiled::TiledDomain`, on a pure-diffusion fixture where the
//!   CPU solver's first-order upwind advection matches the dense kernel's
//!   second-order reconstruction.
//!
//! Every test skips cleanly when no GPU adapter is available.

use physis_discir::tiled::TiledDomain;
use physis_discir::{
    AdvectionDiffusion, AdvectionScheme, Bounds, FaceVector2D, Grid2D, Location, Scalar2D,
};
use physis_gpu::{Device, DsTiledTransportSolver, DsTransportSolver, Grid, TransportModel};

const FLUID_CAPACITY: f64 = 4.0e6;
const FLUID_DIFFUSIVITY: f64 = 1.0e-3;
const SOLID_CAPACITY: f64 = 4.5e6;
const SOLID_DIFFUSIVITY: f64 = 1.0e-2;
const VELOCITY: [f64; 2] = [0.1, -0.05];
const MAX_COURANT: f64 = 0.5;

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

fn coefficient_fields(grid: Grid) -> (Vec<f64>, Vec<f64>) {
    let mut capacity = vec![0.0_f64; grid.len()];
    let mut diffusivity = vec![0.0_f64; grid.len()];
    let nx = f64::from(grid.width());
    let ny = f64::from(grid.height());
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let cx = (f64::from(x) + 0.5) / nx - 0.5;
            let cy = (f64::from(y) + 0.5) / ny - 0.5;
            let inside = (cx * cx + cy * cy).sqrt() <= 0.25;
            let index = grid.index(x, y);
            capacity[index] = if inside {
                SOLID_CAPACITY
            } else {
                FLUID_CAPACITY
            };
            diffusivity[index] = if inside {
                SOLID_DIFFUSIVITY
            } else {
                FLUID_DIFFUSIVITY
            };
        }
    }
    (capacity, diffusivity)
}

fn smooth_field(grid: Grid) -> Vec<f64> {
    let mut field = vec![0.0_f64; grid.len()];
    let nx = f64::from(grid.width());
    let ny = f64::from(grid.height());
    let pi = std::f64::consts::PI;
    for y in 0..grid.height() {
        for x in 0..grid.width() {
            let fx = f64::from(x) / nx;
            let fy = f64::from(y) / ny;
            let bump = (-((fx - 0.3) * (fx - 0.3) + (fy - 0.45) * (fy - 0.45)) / 0.02).exp();
            field[grid.index(x, y)] =
                300.0 + 20.0 * (pi * fx).sin() * (pi * fy).cos() + 12.0 * bump;
        }
    }
    field
}

#[test]
fn negative_advection_moves_a_pulse_across_brick_faces() {
    let Some((device, _guard)) =
        device_or_skip("negative_advection_moves_a_pulse_across_brick_faces")
    else {
        return;
    };
    let grid = Grid::new(16, 16).unwrap();
    let mut initial = vec![0.0; grid.len()];
    initial[grid.index(8, 8)] = 1.0;
    for (velocity, neighbor) in [
        ([-1.0, 0.0], grid.index(7, 8)),
        ([0.0, -1.0], grid.index(8, 7)),
    ] {
        let model = TransportModel::new(
            1.0,
            1.0,
            velocity,
            vec![1.0; grid.len()],
            vec![0.0; grid.len()],
            MAX_COURANT,
        );
        let mut solver = DsTiledTransportSolver::new(&device, grid, [2, 2], model).unwrap();
        solver.upload_state(&initial).unwrap();
        solver.step(0.25).unwrap();
        let field = solver.read_f64().unwrap();
        // The predictor leaves 5/8 of the pulse and puts 1/2 downstream, so the
        // averaged rates are -39/32 and 5/4. These are binary fractions.
        assert_eq!(field[grid.index(8, 8)], 1.0 - 39.0 / 128.0);
        assert_eq!(field[neighbor], 5.0 / 16.0);
    }
}

#[test]
fn tiled_balance_counts_the_physical_walls() {
    let Some((device, _guard)) = device_or_skip("tiled_balance_counts_the_physical_walls") else {
        return;
    };
    let grid = Grid::new(16, 8).unwrap();
    let model = TransportModel::new(
        1.0,
        1.0,
        [1.0, -1.0],
        vec![1.0; grid.len()],
        vec![0.0; grid.len()],
        MAX_COURANT,
    );
    let mut solver = DsTiledTransportSolver::new(&device, grid, [2, 1], model).unwrap();
    assert_eq!(solver.fine_cells(), 0, "a moving fluid takes whole steps");
    solver.upload_state(&vec![1.0; grid.len()]).unwrap();
    solver.step(0.125).unwrap();
    solver.read_f64().unwrap();
    // Unit flux over 8 + 16 faces in each direction for 1/8 second.
    assert_eq!(solver.boundary_totals(), (3.0, 3.0));
}

#[test]
fn tiled_gpu_matches_dense_gpu_bit_for_bit() {
    let Some((device, _guard)) = device_or_skip("tiled_gpu_matches_dense_gpu_bit_for_bit") else {
        return;
    };
    let grid = Grid::new(32, 32).expect("grid");
    let (capacity, diffusivity) = coefficient_fields(grid);
    // A fluid at rest splits into buckets and a moving one does not.
    for velocity in [[0.0, 0.0], VELOCITY] {
        let (capacity, diffusivity) = (capacity.clone(), diffusivity.clone());
        let mut model = TransportModel::new(
            1.0 / 32.0,
            1.0 / 32.0,
            velocity,
            capacity,
            diffusivity,
            MAX_COURANT,
        );
        model.substep_threshold = 0.25;
        compare_tiled_with_dense(&device, grid, &model);
    }
}

fn compare_tiled_with_dense(device: &Device, grid: Grid, model: &TransportModel) {
    let initial = smooth_field(grid);

    let mut dense = DsTransportSolver::new(device, grid, model.clone()).expect("dense solver");
    assert!(dense.coarse_cells() > 0);
    assert_eq!(dense.fine_cells() > 0, model.velocity == [0.0, 0.0]);
    let dt = dense.stable_dt();
    dense.upload_state(&initial).expect("upload");
    for _ in 0..25 {
        dense.step(dt).expect("dense step");
    }
    let reference = dense.read_f64().expect("dense read");
    let (dense_in, dense_out) = dense.boundary_totals();

    for bricks in [[1, 1], [2, 2], [4, 4]] {
        let mut tiled =
            DsTiledTransportSolver::new(device, grid, bricks, model.clone()).expect("tiled solver");
        assert_eq!(
            tiled.stable_dt().to_bits(),
            dt.to_bits(),
            "tiled stable_dt differs from dense for {bricks:?}"
        );
        assert_eq!(tiled.fine_cells(), dense.fine_cells());
        assert_eq!(tiled.coarse_cells(), dense.coarse_cells());
        tiled.upload_state(&initial).expect("upload");
        for _ in 0..25 {
            tiled.step(dt).expect("tiled step");
        }
        let result = tiled.read_f64().expect("tiled read");

        let mut differing = 0usize;
        let mut largest = 0.0_f64;
        for y in 0..grid.height() {
            for x in 0..grid.width() {
                let expected = reference[grid.index(x, y)];
                let actual = result[grid.index(x, y)];
                if actual.to_bits() != expected.to_bits() {
                    differing += 1;
                    largest = largest.max((actual - expected).abs());
                }
            }
        }
        println!("bricks {bricks:?}: {differing} differing cells vs dense, largest {largest:e}");
        assert_eq!(
            differing, 0,
            "the halo gather changed the dense arithmetic for bricks {bricks:?}"
        );
        let (tiled_in, tiled_out) = tiled.boundary_totals();
        println!(
            "bricks {bricks:?}: boundary in/out {:e}/{:e} vs dense {:e}/{:e}",
            tiled_in, tiled_out, dense_in, dense_out
        );
        assert_eq!(tiled_in.to_bits(), dense_in.to_bits());
        assert_eq!(tiled_out.to_bits(), dense_out.to_bits());
    }
}

#[test]
fn tiled_gpu_matches_the_cpu_tiled_solver() {
    let Some((device, _guard)) = device_or_skip("tiled_gpu_matches_the_cpu_tiled_solver") else {
        return;
    };
    const N: usize = 32;
    const INTERVALS: u32 = 20;
    // The GPU carries the step in an `f32` uniform; round the CPU step the
    // same way so the comparison isolates double-single rounding.
    const DT: f64 = 5.0e-3_f32 as f64;

    let cpu_grid = Grid2D::square(1.0, N).expect("cpu grid");
    let gpu_grid = Grid::new(N as u32, N as u32).expect("gpu grid");

    let mut cpu_capacity = Scalar2D::constant(cpu_grid.clone(), Location::Cell, FLUID_CAPACITY);
    let mut cpu_diffusivity =
        Scalar2D::constant(cpu_grid.clone(), Location::Cell, FLUID_DIFFUSIVITY);
    let mut gpu_capacity = vec![0.0_f64; gpu_grid.len()];
    let mut gpu_diffusivity = vec![0.0_f64; gpu_grid.len()];
    for y in 0..N {
        for x in 0..N {
            let inside = x >= N / 2 && y >= N / 2;
            let (capacity, diffusivity) = if inside {
                (SOLID_CAPACITY, SOLID_DIFFUSIVITY)
            } else {
                (FLUID_CAPACITY, FLUID_DIFFUSIVITY)
            };
            cpu_capacity.set_value(x, y, capacity);
            cpu_diffusivity.set_value(x, y, diffusivity);
            let index = gpu_grid.index(x as u32, y as u32);
            gpu_capacity[index] = capacity;
            gpu_diffusivity[index] = diffusivity;
        }
    }

    let pi = std::f64::consts::PI;
    let mut cpu_field = Scalar2D::from_fn(cpu_grid.clone(), Location::Cell, |x, y| {
        let bump = (-((x - 0.3) * (x - 0.3) + (y - 0.55) * (y - 0.55)) / 0.02).exp();
        300.0 + 20.0 * (pi * x).sin() * (pi * y).cos() + 12.0 * bump
    });
    cpu_field.set_bounds(Bounds::neumann());

    let model = AdvectionDiffusion::from_fields(
        FaceVector2D::uniform(&cpu_grid, [0.0, 0.0]),
        cpu_diffusivity,
    )
    .with_capacity(cpu_capacity)
    .with_scheme(AdvectionScheme::Upwind)
    .with_bounds(Bounds::neumann());
    let mut domain = TiledDomain::from_field(&cpu_field, [2, 2], model).expect("tiled domain");
    domain.schedule_mut().config_mut().dt = DT;
    domain.schedule_mut().config_mut().fine_activity = 0.0;
    domain.schedule_mut().config_mut().sleep_activity = -1.0;
    domain.run(INTERVALS);
    assert!(
        domain.schedule().asleep().is_empty(),
        "nothing may sleep in the equivalence run"
    );
    let cpu_out = domain.to_field();

    let mut gpu_field = vec![0.0_f64; gpu_grid.len()];
    for y in 0..N {
        for x in 0..N {
            gpu_field[gpu_grid.index(x as u32, y as u32)] = cpu_field.value(x as isize, y as isize);
        }
    }

    let mut transport = TransportModel::new(
        1.0 / N as f64,
        1.0 / N as f64,
        [0.0, 0.0],
        gpu_capacity,
        gpu_diffusivity,
        MAX_COURANT,
    );
    transport.substep_threshold = 0.0;
    let mut tiled =
        DsTiledTransportSolver::new(&device, gpu_grid, [2, 2], transport).expect("tiled solver");
    assert_eq!(tiled.fine_cells(), N * N, "every cell must be fine");
    tiled.upload_state(&gpu_field).expect("upload");
    for _ in 0..INTERVALS {
        // One CPU interval is two Euler sub-steps of DT; one GPU local step is
        // two fine sub-steps of requested / 2.
        tiled.step(2.0 * DT).expect("step");
    }
    let gpu_out = tiled.read_f64().expect("read");

    let mut largest = 0.0_f64;
    let mut largest_relative = 0.0_f64;
    for y in 0..N {
        for x in 0..N {
            let expected = cpu_out.value(x as isize, y as isize);
            let actual = gpu_out[gpu_grid.index(x as u32, y as u32)];
            let difference = (actual - expected).abs();
            largest = largest.max(difference);
            largest_relative = largest_relative.max(difference / expected.abs().max(1.0));
        }
    }
    println!("tiled GPU vs CPU tiled solver: largest {largest:e}, relative {largest_relative:e}");
    // Double-single carries about 48 bits, so the accumulated rounding against
    // an `f64` reference stays well inside 1e-9; the tiled and dense GPU
    // solvers agree bit for bit (previous test).
    assert!(
        largest_relative < 1.0e-9,
        "tiled GPU drifted from the CPU tiled solver by {largest_relative:e}"
    );
}

#[test]
fn tiled_rejects_a_decomposition_that_does_not_divide_the_grid() {
    let Some((device, _guard)) =
        device_or_skip("tiled_rejects_a_decomposition_that_does_not_divide_the_grid")
    else {
        return;
    };
    let grid = Grid::new(32, 32).expect("grid");
    let (capacity, diffusivity) = coefficient_fields(grid);
    let model = TransportModel::new(
        1.0 / 32.0,
        1.0 / 32.0,
        VELOCITY,
        capacity,
        diffusivity,
        MAX_COURANT,
    );
    assert!(DsTiledTransportSolver::new(&device, grid, [3, 3], model.clone()).is_err());
    assert!(DsTiledTransportSolver::new(&device, grid, [0, 1], model).is_err());
}
