//! Same cells, same stencil, different cuts: what does 3D tiling cost?
//!
//! The test does not assert that tiling is faster. On one CPU thread it is
//! slower, because every substep rebuilds a padded field per brick; the
//! measured ratio is printed so the claim can be checked rather than assumed.

use std::time::{Duration, Instant};

use physis_discir::tiled3d::TiledDomain3D;
use physis_discir::*;

const N: usize = 32;
const INTERVALS: u32 = 30;

fn model(grid: &Grid3D) -> AdvectionDiffusion3D {
    AdvectionDiffusion3D::uniform(grid, [0.3, 0.1, -0.2], 5.0e-4)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic())
}

fn field(grid: &Grid3D) -> Scalar3D {
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        let gaussian = (-((x - 0.4) * (x - 0.4) + (y - 0.5) * (y - 0.5) + (z - 0.45) * (z - 0.45))
            / 0.02)
            .exp();
        gaussian + 0.05 * x
    });
    field.set_bounds(Bounds3D::periodic());
    field
}

fn time_run(
    bricks: [usize; 3],
    grid: &Grid3D,
    model: AdvectionDiffusion3D,
    dt: f64,
) -> (Duration, Scalar3D, f64) {
    let mut domain = TiledDomain3D::from_field(&field(grid), bricks, model).expect("valid cut");
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 0.0;
    config.sleep_activity = -1.0;
    let report = domain.run(INTERVALS);
    let drift = report.scalar_drift_relative();
    println!("{bricks:?} bricks: {report}");
    (report.elapsed, domain.to_field(), drift)
}

#[test]
fn one_brick_versus_sixty_four_bricks_on_the_same_cells() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let model = model(&grid);
    let dt = 0.5 * CflControl3D::new(0.4).stable_dt(&model).unwrap();

    let (one_time, dense, dense_drift) = time_run([1, 1, 1], &grid, model.clone(), dt);
    let (tiled_time, tiled, tiled_drift) = time_run([4, 4, 4], &grid, model.clone(), dt);

    // The dense stencil on a single field, for context: the 1-brick run pays
    // the padded-field gather too.
    let clock = Instant::now();
    let dense_model = model.with_time(TimeScheme::Euler);
    let mut state = field(&grid);
    for _ in 0..INTERVALS * 2 {
        state = state.advance(&dense_model, dt).unwrap().state;
    }
    let stencil_time = clock.elapsed();

    assert!(dense_drift < 1e-12);
    assert!(tiled_drift < 1e-12);
    let mut differing = 0;
    for (i, j, k) in grid.iter_cells() {
        if dense.value(i as isize, j as isize, k as isize).to_bits()
            != tiled.value(i as isize, j as isize, k as isize).to_bits()
        {
            differing += 1;
        }
    }
    assert_eq!(differing, 0, "the cuts must agree exactly");

    let ratio = tiled_time.as_secs_f64() / one_time.as_secs_f64();
    println!(
        "speed: 1 brick {:.2} ms, 4x4x4 bricks {:.2} ms, dense stencil {:.2} ms; \
         4x4x4/1 brick {ratio:.2}x, 4x4x4/dense {:.2}x, on {} cells x {INTERVALS} intervals",
        one_time.as_secs_f64() * 1e3,
        tiled_time.as_secs_f64() * 1e3,
        stencil_time.as_secs_f64() * 1e3,
        tiled_time.as_secs_f64() / stencil_time.as_secs_f64(),
        grid.cell_count()
    );
}
