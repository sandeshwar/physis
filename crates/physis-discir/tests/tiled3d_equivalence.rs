//! The same 3D field cut into 1, 8 and 64 cubic bricks must agree bit for bit.
//!
//! The 7-point stencil only reads a cell and its six von Neumann neighbours,
//! so a brick that gathers one halo layer runs exactly the dense arithmetic.
//! Any difference is a ghost-exchange bug: a halo cell filled from the wrong
//! neighbour, or a face flux that is not the one the dense run computed.

use physis_discir::tiled3d::TiledDomain3D;
use physis_discir::*;

const N: usize = 32;
const INTERVALS: u32 = 20;

fn initial(x: f64, y: f64, z: f64) -> f64 {
    let gaussian = (-((x - 0.32) * (x - 0.32) + (y - 0.45) * (y - 0.45) + (z - 0.38) * (z - 0.38))
        / 0.02)
        .exp();
    gaussian + 0.1 * x + 0.05 * y - 0.03 * z
}

fn model(grid: &Grid3D) -> AdvectionDiffusion3D {
    let mut diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, 2.0e-3);
    let mut capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                if i >= grid.nx() / 2 && j >= grid.ny() / 2 && k >= grid.nz() / 2 {
                    diffusivity.set_value(i, j, k, 5.0e-4);
                    capacity.set_value(i, j, k, 2.5);
                }
            }
        }
    }
    AdvectionDiffusion3D::from_fields(FaceVector3D::uniform(grid, [0.3, -0.2, 0.25]), diffusivity)
        .with_capacity(capacity)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic())
}

fn fine_dt(model: &AdvectionDiffusion3D) -> f64 {
    CflControl3D::new(0.4)
        .stable_dt(model)
        .expect("the model has a finite CFL limit")
}

fn run_tiled(
    field: &Scalar3D,
    bricks: [usize; 3],
    model: AdvectionDiffusion3D,
    dt: f64,
) -> Scalar3D {
    let mut domain = TiledDomain3D::from_field(field, bricks, model).expect("the cut is valid");
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 0.0;
    config.sleep_activity = -1.0;
    domain.run(INTERVALS);
    assert!(
        domain.schedule().asleep().is_empty(),
        "nothing may sleep in the equivalence run"
    );
    domain.to_field()
}

#[test]
fn brick_cuts_are_bitwise_equivalent() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let model = model(&grid);
    let dt = fine_dt(&model);
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, initial);
    field.set_bounds(Bounds3D::periodic());

    let one = run_tiled(&field, [1, 1, 1], model.clone(), dt);
    let eight = run_tiled(&field, [2, 2, 2], model.clone(), dt);
    let sixty_four = run_tiled(&field, [4, 4, 4], model.clone(), dt);

    let mut differences = 0;
    let mut largest = 0.0f64;
    for (i, j, k) in grid.iter_cells() {
        let reference = one.value(i as isize, j as isize, k as isize);
        for other in [&eight, &sixty_four] {
            let value = other.value(i as isize, j as isize, k as isize);
            if value.to_bits() != reference.to_bits() {
                differences += 1;
                largest = largest.max((value - reference).abs());
            }
        }
    }
    println!(
        "1 vs 2x2x2 vs 4x4x4 bricks: {differences} differing cells, largest difference {largest:e}"
    );
    assert_eq!(differences, 0, "the ghost exchange changed the result");
    assert!(one.max_abs() > 0.1);
}

#[test]
fn one_brick_matches_the_dense_stencil() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let model = model(&grid);
    let dt = fine_dt(&model);
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, initial);
    field.set_bounds(Bounds3D::periodic());

    let tiled = run_tiled(&field, [1, 1, 1], model.clone(), dt);

    let dense_model = model.clone().with_time(TimeScheme::Euler);
    let mut dense = field.clone();
    for _ in 0..INTERVALS * 2 {
        dense = dense.advance(&dense_model, dt).unwrap().state;
    }

    let mut differing = 0;
    let mut largest = 0.0f64;
    for (i, j, k) in grid.iter_cells() {
        let expected = dense.value(i as isize, j as isize, k as isize);
        let actual = tiled.value(i as isize, j as isize, k as isize);
        if actual.to_bits() != expected.to_bits() {
            differing += 1;
            largest = largest.max((actual - expected).abs());
        }
    }
    println!(
        "1 brick vs dense 3D Euler/upwind: {differing} differing cells, largest difference {largest:e}"
    );
    assert!(
        differing == 0,
        "the per-brick stencil must reproduce the dense one bit for bit"
    );
}
