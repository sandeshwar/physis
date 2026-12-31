//! Four-by-four bricks, 200 intervals: the conserved totals may only move by
//! rounding.
//!
//! The advective runs wrap periodically so the discrete boundary faces cancel
//! exactly; the conduction-only run uses walls, whose mirror ghost makes the
//! diffusive wall flux identically zero. Both are closed in the sense that the
//! scheme conserves the reported total rather than merely accounting for a
//! boundary leak.

use physis_discir::tiled::{Activity, TiledDomain};
use physis_discir::*;

const N: usize = 64;
const INTERVALS: u32 = 200;
const TOLERANCE: f64 = 1e-12;

fn initial(x: f64, y: f64) -> f64 {
    (-((x - 0.35) * (x - 0.35) + (y - 0.6) * (y - 0.6)) / 0.03).exp()
}

fn uniform_model(grid: &Grid2D) -> AdvectionDiffusion {
    AdvectionDiffusion::uniform(grid, [0.25, 0.1], 5.0e-4)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::periodic())
}

fn coarse_safe_dt(model: &AdvectionDiffusion) -> f64 {
    // The coarse bucket advances with 2 dt, so aim at half the admissible CFL.
    0.5 * CflControl::new(0.4).stable_dt(model).unwrap()
}

fn periodic_field(grid: &Grid2D, function: impl Fn(f64, f64) -> f64) -> Scalar2D {
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, function);
    field.set_bounds(Bounds::periodic());
    field
}

#[test]
fn mass_is_conserved_over_200_intervals_on_sixteen_bricks() {
    let grid = Grid2D::square(1.0, N).unwrap();
    let model = uniform_model(&grid);
    let dt = coarse_safe_dt(&model);
    let field = periodic_field(&grid, initial);

    let mut domain = TiledDomain::from_field(&field, [4, 4], model).unwrap();
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 0.0;
    config.sleep_activity = -1.0;
    let report = domain.run(INTERVALS);
    println!("{report}");

    assert_eq!(report.bricks, 16);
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
    let grid = Grid2D::square(1.0, N).unwrap();
    let model = uniform_model(&grid);
    let dt = coarse_safe_dt(&model);
    // A gentle background slope keeps the far bricks in the coarse bucket
    // while the Gaussian blob keeps its neighbourhood fine.
    let field = periodic_field(&grid, |x, y| initial(x, y) + 0.01 * (x + 0.5 * y));

    let mut domain = TiledDomain::from_field(&field, [4, 4], model).unwrap();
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
    let grid = Grid2D::square(1.0, N).unwrap();
    let mut diffusivity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0e-3);
    let mut capacity = Scalar2D::constant(grid.clone(), Location::Cell, 1.0);
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            if i >= grid.nx() / 2 {
                capacity.set_value(i, j, 3.0);
                diffusivity.set_value(i, j, 5.0e-4);
            }
        }
    }
    let model = AdvectionDiffusion::from_fields(FaceVector2D::zero(&grid), diffusivity)
        .with_capacity(capacity)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::neumann());
    let dt = coarse_safe_dt(&model);
    // Zero velocity, so the piecewise capacity would make mass and energy
    // different sums if the field crossed the interface.
    let field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| initial(x, y) + 0.2);

    let mut domain = TiledDomain::from_field(&field, [4, 4], model).unwrap();
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 0.0;
    config.sleep_activity = -1.0;
    let report = domain.run(INTERVALS);
    println!("{report}");

    // With a per-cell capacity the update conserves `sum(capacity * value)`,
    // not the bare sum: redistributing across the capacity interface changes
    // the raw total while the energy stays fixed.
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
    let grid = Grid2D::square(1.0, N).unwrap();
    let model = uniform_model(&grid);
    let dt = coarse_safe_dt(&model);
    let field = periodic_field(&grid, initial);

    let mut domain = TiledDomain::from_field(&field, [4, 4], model)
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

/// Flow through open sides carries energy in and out. The report counts it, so
/// what is left of the change is rounding, also where the capacity varies.
#[test]
fn energy_carried_through_open_sides_is_counted() {
    let grid = Grid2D::square(1.0, N).unwrap();
    // The capacity only varies across the flow, so the flow keeps its energy.
    let velocity = [0.25, 0.0];
    let model = AdvectionDiffusion::uniform(&grid, velocity, 5.0e-4)
        .with_capacity(Scalar2D::from_fn(grid.clone(), Location::Cell, |_, y| {
            if y < 0.5 { 1.0 } else { 3.0 }
        }))
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::neumann());
    let mut field = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        1.0 + 0.2 * x + initial(x, y)
    });
    field.set_bounds(Bounds::neumann());
    let dt = coarse_safe_dt(&model);

    let mut domain = TiledDomain::from_field(&field, [4, 4], model).unwrap();
    domain.schedule_mut().config_mut().dt = dt;
    // Each report covers its own run.
    for _ in 0..2 {
        let report = domain.run(INTERVALS / 2);
        println!("{report}");
        assert!(report.energy_in > 0.0 && report.energy_out > 0.0);
        let change = (report.energy_end - report.energy_start).abs();
        assert!(change > 1e-3 * report.energy_start, "change {change}");
        assert!(
            report.energy_drift_relative() < TOLERANCE,
            "energy drift {:e}",
            report.energy_drift_relative()
        );
    }
}
