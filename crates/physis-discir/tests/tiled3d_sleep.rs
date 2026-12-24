//! A quiescent brick sleeps, a front wakes it, and the total never moves.
//!
//! The domain is four `16x16x16` bricks in a row. A compact block of scalar
//! starts in the left half and is advected rightwards; the right half is
//! exactly zero, so its activity decays to zero and it falls asleep. When the
//! front reaches the shared face the boundary flux wakes it *before* the
//! update, so the flux it receives is not lost.

use physis_discir::tiled3d::TiledDomain3D;
use physis_discir::*;
use physis_space::Key3;

const NX: usize = 64;
const NY: usize = 16;
const NZ: usize = 16;
const SPEED: f64 = 0.5;

fn field(grid: &Grid3D) -> Scalar3D {
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        if x < 0.25 && (y - 0.5).abs() < 0.25 && (z - 0.5).abs() < 0.25 {
            1.0
        } else {
            0.0
        }
    });
    field.set_bounds(Bounds3D::periodic());
    field
}

fn model(grid: &Grid3D) -> AdvectionDiffusion3D {
    AdvectionDiffusion3D::uniform(grid, [SPEED, 0.0, 0.0], 0.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic())
}

fn domain(grid: &Grid3D) -> TiledDomain3D {
    let model = model(grid);
    let mut domain =
        TiledDomain3D::from_field(&field(grid), [4, 1, 1], model.clone()).expect("four bricks fit");
    let dt = 0.8 * CflControl3D::new(0.5).stable_dt(&model).unwrap();
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 1e-3;
    config.sleep_activity = 1e-6;
    config.sleep_after = 3;
    config.wake_flux = 0.0;
    domain
}

#[test]
fn quiescent_brick_sleeps_until_the_front_arrives() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, NX, NY, NZ).unwrap();
    let mut domain = domain(&grid);
    let right = Key3::new(domain.level(), [2, 0, 0]);

    // Phase 1: the block is still in the left brick; the right one goes quiet.
    let quiet = domain.run(6);
    println!("{quiet}");
    assert!(
        quiet.steps.skipped_brick_steps > 0,
        "the right brick should have skipped substeps"
    );
    assert!(
        domain.schedule().is_asleep(right),
        "the right brick is inert"
    );

    // Phase 2: the front reaches the shared face and wakes it.
    let arrival = domain.run(50);
    println!("{arrival}");
    assert!(arrival.wakes >= 1, "the front should wake the brick");
    assert!(
        !domain.schedule().is_asleep(right),
        "the right brick must be awake after the front"
    );

    let state = domain.to_field();
    let mut right_total = 0.0;
    for k in 0..NZ {
        for j in 0..NY {
            for i in NX / 2..NX {
                right_total += state.value(i as isize, j as isize, k as isize);
            }
        }
    }
    assert!(
        right_total > 0.05,
        "the front should have crossed: {right_total}"
    );

    let total = quiet.scalar_start;
    let drift = (arrival.scalar_end - total).abs() / total;
    println!(
        "skipped {} brick-steps, {} wakes, total {total:.17} -> {:.17} (rel drift {drift:e})",
        quiet.steps.skipped_brick_steps + arrival.steps.skipped_brick_steps,
        quiet.wakes + arrival.wakes,
        arrival.scalar_end
    );
    assert!(drift < 1e-12, "the conserved total moved by {drift:e}");
}
