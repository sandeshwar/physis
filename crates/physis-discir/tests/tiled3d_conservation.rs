//! Eight cubic bricks, 200 intervals: the conserved totals may only move by
//! rounding.
//!
//! The advective runs wrap periodically so the discrete boundary faces cancel
//! exactly; the conduction-only run uses walls, whose mirror ghost makes the
//! diffusive wall flux identically zero.

use physis_discir::tiled3d::{Activity, TiledDomain3D};
use physis_discir::*;

const N: usize = 16;
const INTERVALS: u32 = 200;
const TOLERANCE: f64 = 1e-12;

fn initial(x: f64, y: f64, z: f64) -> f64 {
    (-((x - 0.35) * (x - 0.35) + (y - 0.6) * (y - 0.6) + (z - 0.45) * (z - 0.45)) / 0.03).exp()
}

fn uniform_model(grid: &Grid3D) -> AdvectionDiffusion3D {
    AdvectionDiffusion3D::uniform(grid, [0.25, 0.1, -0.15], 5.0e-4)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic())
}

fn coarse_safe_dt(model: &AdvectionDiffusion3D) -> f64 {
    // The coarse bucket advances with 2 dt, so aim at half the admissible CFL.
    0.5 * CflControl3D::new(0.4).stable_dt(model).unwrap()
}

fn periodic_field(grid: &Grid3D, function: impl Fn(f64, f64, f64) -> f64) -> Scalar3D {
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, function);
    field.set_bounds(Bounds3D::periodic());
    field
}

#[test]
fn mass_is_conserved_over_200_intervals_on_eight_bricks() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let model = uniform_model(&grid);
    let dt = coarse_safe_dt(&model);
    let field = periodic_field(&grid, initial);

    let mut domain = TiledDomain3D::from_field(&field, [2, 2, 2], model).unwrap();
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 0.0;
    config.sleep_activity = -1.0;
    let report = domain.run(INTERVALS);
    println!("{report}");

    assert_eq!(report.bricks, 8);
    assert_eq!(report.steps.coarse_brick_steps, 0);
    assert!(
        report.scalar_drift_relative() < TOLERANCE,
        "mass drift {:e}",
        report.scalar_drift_relative()
    );
    assert!(
        report.energy_drift_relative() < TOLERANCE,
        "energy drift {:e}",
        report.energy_drift_relative()
    );
}

#[test]
fn mixed_buckets_stay_conservative() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let model = uniform_model(&grid);
    let dt = coarse_safe_dt(&model);
    // A localized blob keeps one brick fine; the gentle background slope
    // keeps the other seven in the coarse bucket.
    let field = periodic_field(&grid, |x, y, z| {
        let blob =
            (-((x - 0.1) * (x - 0.1) + (y - 0.9) * (y - 0.9) + (z - 0.1) * (z - 0.1)) / 0.01).exp();
        blob + 0.01 * (x + 0.5 * y - 0.25 * z)
    });

    let mut domain = TiledDomain3D::from_field(&field, [2, 2, 2], model).unwrap();
    // A two-substep interval must accommodate twice the background
    // gradient (0.01 / 16) within its activity budget.
    domain.schedule_mut().config_mut().fine_activity = 2e-3;
    domain.schedule_mut().config_mut().dt = dt;
    let report = domain.run(INTERVALS);
    println!("{report}");

    assert!(report.steps.fine_brick_steps > 0);
    assert!(report.steps.coarse_brick_steps > 0);
    assert!(
        report.scalar_drift_relative() < TOLERANCE,
        "mass drift {:e}",
        report.scalar_drift_relative()
    );
    assert!(
        report.energy_drift_relative() < TOLERANCE,
        "energy drift {:e}",
        report.energy_drift_relative()
    );
}

#[test]
fn conduction_only_conserves_energy_with_piecewise_capacity() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let mut diffusivity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0e-3);
    let mut capacity = Scalar3D::constant(grid.clone(), Location3D::Cell, 1.0);
    for k in 0..grid.nz() {
        for j in 0..grid.ny() {
            for i in 0..grid.nx() {
                if i >= grid.nx() / 2 {
                    capacity.set_value(i, j, k, 3.0);
                    diffusivity.set_value(i, j, k, 5.0e-4);
                }
            }
        }
    }
    let model = AdvectionDiffusion3D::from_fields(FaceVector3D::zero(&grid), diffusivity)
        .with_capacity(capacity)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::neumann());
    let dt = coarse_safe_dt(&model);
    let field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        initial(x, y, z) + 0.2
    });

    let mut domain = TiledDomain3D::from_field(&field, [2, 2, 2], model).unwrap();
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 0.0;
    config.sleep_activity = -1.0;
    let report = domain.run(INTERVALS);
    println!("{report}");

    let (mass, energy) = domain.totals();
    assert!(
        (energy - mass).abs() > 1e-3 * mass,
        "energy and mass coincide"
    );
    assert!(
        report.scalar_drift_relative() > 1e-6,
        "a capacity-weighted scalar should still move mass: {:e}",
        report.scalar_drift_relative()
    );
    assert!(
        report.energy_drift_relative() < TOLERANCE,
        "energy drift {:e}",
        report.energy_drift_relative()
    );
}

#[test]
fn local_cfl_activity_also_drives_the_schedule() {
    let grid = Grid3D::cube(1.0, N).unwrap();
    let model = uniform_model(&grid);
    let dt = coarse_safe_dt(&model);
    let field = periodic_field(&grid, initial);

    let mut domain = TiledDomain3D::from_field(&field, [2, 2, 2], model)
        .unwrap()
        .with_activity(Activity::LocalCfl);
    domain.schedule_mut().config_mut().dt = dt;
    let report = domain.run(10);
    println!("{report}");
    assert!(report.steps.fine_brick_steps > 0);
    assert!(
        report.scalar_drift_relative() < TOLERANCE,
        "mass drift {:e}",
        report.scalar_drift_relative()
    );
}
