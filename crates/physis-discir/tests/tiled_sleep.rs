//! A quiescent brick sleeps, a front wakes it, and the total never moves.
//!
//! The domain is two `32x32` bricks side by side. A compact block of scalar
//! starts in the left half and is advected rightwards; the right half is
//! exactly zero, so its activity decays to zero and it falls asleep. When the
//! front reaches the shared face the boundary flux wakes it *before* the
//! update, so the flux it receives is not lost.

use physis_discir::tiled::TiledDomain;
use physis_discir::*;
use physis_space::Key;

const NX: usize = 64;
const NY: usize = 32;
const SPEED: f64 = 0.5;

fn field(grid: &Grid2D) -> Scalar2D {
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        if x < 0.25 && (y - 0.5).abs() < 0.25 {
            1.0
        } else {
            0.0
        }
    });
    field.set_bounds(Bounds::periodic());
    field
}

fn model(grid: &Grid2D) -> AdvectionDiffusion {
    AdvectionDiffusion::uniform(grid, [SPEED, 0.0], 0.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::periodic())
}

fn domain(grid: &Grid2D) -> TiledDomain {
    let model = model(grid);
    let mut domain =
        TiledDomain::from_field(&field(grid), [2, 1], model.clone()).expect("two bricks fit");
    let dt = 0.8 * CflControl::new(0.5).stable_dt(&model).unwrap();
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
    let grid = Grid2D::new(0.0, 0.0, 1.0, 1.0, NX, NY).unwrap();
    let mut domain = domain(&grid);
    let right = Key::new(domain.level(), [1, 0]);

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
    let arrival = domain.run(80);
    println!("{arrival}");
    assert!(arrival.wakes >= 1, "the front should wake the brick");
    assert!(
        !domain.schedule().is_asleep(right),
        "the right brick must be awake after the front"
    );

    let state = domain.to_field();
    let mut right_total = 0.0;
    for j in 0..NY {
        for i in NX / 2..NX {
            right_total += state.value(i as isize, j as isize);
        }
    }
    assert!(
        right_total > 0.05,
        "the front should have crossed: {right_total}"
    );

    let total = quiet.scalar_start + 0.0;
    let drift = (arrival.scalar_end - total).abs() / total;
    println!(
        "skipped {} brick-steps, {} wakes, total {total:.17} -> {:.17} (rel drift {drift:e})",
        quiet.steps.skipped_brick_steps + arrival.steps.skipped_brick_steps,
        quiet.wakes + arrival.wakes,
        arrival.scalar_end
    );
    assert!(drift < 1e-12, "the conserved total moved by {drift:e}");
}
