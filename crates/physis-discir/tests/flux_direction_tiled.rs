//! Tiled bricks must reproduce the dense stencil bit for bit when both normal
//! velocity components are negative.
//!
//! `tiled_equivalence` drives `[+0.3, -0.2]`, so it covers the `+x` and `-y`
//! upstream faces only. This case drives `[-0.3, -0.2]` to exercise the `-x`
//! face as well; with a one-cell halo the supported first-order upwind
//! reconstruction reads exactly the cells a brick owns or gathers.

use physis_discir::tiled::TiledDomain;
use physis_discir::*;

const N: usize = 64;
const INTERVALS: u32 = 30;
const VELOCITY: [f64; 2] = [-0.3, -0.2];

fn initial(x: f64, y: f64) -> f64 {
    let gaussian = (-((x - 0.32) * (x - 0.32) + (y - 0.45) * (y - 0.45)) / 0.02).exp();
    gaussian + 0.1 * x + 0.05 * y
}

fn model(grid: &Grid2D) -> AdvectionDiffusion {
    let mut diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, 2.0e-3);
    let mut capacity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            if i >= grid.nx() / 2 && j >= grid.ny() / 2 {
                diffusivity.set_value(i, j, 5.0e-4);
                capacity.set_value(i, j, 2.5);
            }
        }
    }
    AdvectionDiffusion::from_fields(FaceVector2D::uniform(grid, VELOCITY), diffusivity)
        .with_capacity(capacity)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::periodic())
}

fn run_tiled(field: &Scalar2D, bricks: [usize; 2], model: AdvectionDiffusion, dt: f64) -> Scalar2D {
    let mut domain = TiledDomain::from_field(field, bricks, model).expect("the cut is valid");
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
fn negative_directions_are_bitwise_equivalent_across_brick_cuts() {
    let grid = Grid2D::square(1.0, N).unwrap();
    let model = model(&grid);
    let dt = CflControl::new(0.4)
        .stable_dt(&model)
        .expect("the model has a finite CFL limit");
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, initial);
    field.set_bounds(Bounds::periodic());

    let one = run_tiled(&field, [1, 1], model.clone(), dt);
    let four = run_tiled(&field, [2, 2], model.clone(), dt);
    let sixteen = run_tiled(&field, [4, 4], model, dt);

    let mut differences = 0;
    let mut largest = 0.0f64;
    for (i, j) in grid.iter_cells() {
        let reference = one.value(i as isize, j as isize);
        for other in [&four, &sixteen] {
            let value = other.value(i as isize, j as isize);
            if value.to_bits() != reference.to_bits() {
                differences += 1;
                largest = largest.max((value - reference).abs());
            }
        }
    }
    println!(
        "negative flow, 1 vs 2x2 vs 4x4 bricks: {differences} differing cells, largest {largest:e}"
    );
    assert_eq!(differences, 0, "the ghost exchange changed the result");
    assert!(one.max_abs() > 0.1);
}
