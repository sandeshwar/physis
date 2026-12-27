//! Stability, material transport and externally changed state in tiled solvers.

use physis_discir::tiled::{Activity, TiledDomain};
use physis_discir::tiled3d::TiledDomain3D;
use physis_discir::*;
use physis_space::schedule::ScheduleConfig;

fn cfl_config(dt: f64) -> ScheduleConfig {
    ScheduleConfig {
        dt,
        fine_activity: 1.0,
        ..ScheduleConfig::default()
    }
}

#[test]
fn diffusion_cfl_three_quarters_keeps_two_fine_steps() {
    let grid = Grid2D::square(8.0, 8).unwrap();
    let model =
        AdvectionDiffusion::uniform(&grid, [0.0; 2], 1.0).with_scheme(AdvectionScheme::Upwind);
    let mut field = Scalar2D::cell(grid);
    field.set_value(4, 4, 1.0);
    let mut domain = TiledDomain::from_field(&field, [1; 2], model)
        .unwrap()
        .with_schedule(cfl_config(0.75 / 4.0))
        .with_activity(Activity::LocalCfl);
    let report = domain.run(1);
    assert_eq!(report.steps.fine_brick_steps, 2);
    // Two explicit steps. A single double step instead gives -0.5.
    assert_eq!(
        domain.to_field().value(4, 4),
        0.25_f64.powi(2) + 4.0 * (0.75_f64 / 4.0).powi(2)
    );
}

#[test]
fn diffusion_cfl_three_quarters_keeps_two_fine_steps_3d() {
    let grid = Grid3D::cube(8.0, 8).unwrap();
    let model =
        AdvectionDiffusion3D::uniform(&grid, [0.0; 3], 1.0).with_scheme(AdvectionScheme::Upwind);
    let mut field = Scalar3D::cell(grid);
    field.set_value(4, 4, 4, 1.0);
    let mut domain = TiledDomain3D::from_field(&field, [1; 3], model)
        .unwrap()
        .with_schedule(cfl_config(0.75 / 6.0))
        .with_activity(Activity::LocalCfl);
    let report = domain.run(1);
    assert_eq!(report.steps.fine_brick_steps, 2);
    assert_eq!(
        domain.to_field().value(4, 4, 4),
        0.25_f64.powi(2) + 6.0 * (0.75_f64 / 6.0).powi(2)
    );
}

#[test]
fn periodic_material_jump_has_one_flux_and_conserves_energy() {
    let grid = Grid2D::square(8.0, 8).unwrap();
    let mut model = AdvectionDiffusion::uniform(&grid, [0.5, 0.0], 1.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::periodic());
    let mut field = Scalar2D::cell(grid);
    field.set_bounds(Bounds::periodic());
    for j in 0..8 {
        model.capacity.set_value(7, j, 2.0);
        model.diffusivity.set_value(7, j, 1.5);
        field.set_value(7, j, 1.0);
    }
    let flux = face_fluxes(&field, &model);
    // Advective flux is 0.5*2; the harmonic mean of 1 and 3 is 1.5.
    assert_eq!(flux.x_at(0, 0), 2.5);
    assert_eq!(flux.x_at(8, 0), 2.5);
    let mut domain = TiledDomain::from_field(&field, [1; 2], model).unwrap();
    domain.schedule_mut().config_mut().dt = 0.01;
    assert!(domain.run(4).energy_drift_relative() < 1e-12);
}

#[test]
fn periodic_material_jump_has_one_flux_and_conserves_energy_3d() {
    let grid = Grid3D::cube(8.0, 8).unwrap();
    let mut model = AdvectionDiffusion3D::uniform(&grid, [0.0, 0.0, -0.5], 1.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic());
    let mut field = Scalar3D::cell(grid);
    field.set_bounds(Bounds3D::periodic());
    for j in 0..8 {
        for i in 0..8 {
            model.capacity.set_value(i, j, 0, 2.0);
            model.diffusivity.set_value(i, j, 0, 1.5);
            field.set_value(i, j, 0, 1.0);
        }
    }
    let flux = face_fluxes3d(&field, &model);
    assert_eq!(flux.z_at(0, 0, 0), -2.5);
    assert_eq!(flux.z_at(0, 0, 8), -2.5);
    let mut domain = TiledDomain3D::from_field(&field, [1; 3], model).unwrap();
    domain.schedule_mut().config_mut().dt = 0.01;
    assert!(domain.run(4).energy_drift_relative() < 1e-12);
}

#[test]
fn external_field_and_boundary_changes_reactivate_sleepers() {
    let grid = Grid2D::square(8.0, 8).unwrap();
    let model =
        AdvectionDiffusion::uniform(&grid, [0.0; 2], 1.0).with_scheme(AdvectionScheme::Upwind);
    let mut field = Scalar2D::cell(grid);
    let mut domain = TiledDomain::from_field(&field, [1; 2], model).unwrap();
    domain.schedule_mut().config_mut().dt = 0.01;
    assert_eq!(domain.run(3).sleeps, 1);
    field.set_value(4, 4, 1.0);
    domain.set_field(&field).unwrap();
    domain.run(1);
    assert!(domain.to_field().value(3, 4) > 0.0);

    field.fill([0.0]);
    domain.set_field(&field).unwrap();
    assert_eq!(domain.run(3).sleeps, 1);
    domain.set_bounds(Bounds::dirichlet(1.0));
    domain.run(1);
    assert!(domain.to_field().value(0, 4) > 0.0);
}

#[test]
fn external_field_and_boundary_changes_reactivate_sleepers_3d() {
    let grid = Grid3D::cube(8.0, 8).unwrap();
    let model =
        AdvectionDiffusion3D::uniform(&grid, [0.0; 3], 1.0).with_scheme(AdvectionScheme::Upwind);
    let mut field = Scalar3D::cell(grid);
    let mut domain = TiledDomain3D::from_field(&field, [1; 3], model).unwrap();
    domain.schedule_mut().config_mut().dt = 0.01;
    assert_eq!(domain.run(3).sleeps, 1);
    field.set_value(4, 4, 4, 1.0);
    domain.set_field(&field).unwrap();
    domain.run(1);
    assert!(domain.to_field().value(3, 4, 4) > 0.0);

    field.fill([0.0]);
    domain.set_field(&field).unwrap();
    assert_eq!(domain.run(3).sleeps, 1);
    domain.set_bounds(Bounds3D::dirichlet(1.0));
    domain.run(1);
    assert!(domain.to_field().value(0, 4, 4) > 0.0);
}
