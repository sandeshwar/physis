//! Shared fluxes and boundary data must survive brick scheduling.
use physis_discir::{tiled::TiledDomain, tiled3d::TiledDomain3D, *};

#[test]
fn periodic_transfer_is_conservative_across_sleeping_bricks() {
    let grid = Grid2D::new(0., 0., 16., 8., 16, 8).unwrap();
    let mut state = Scalar2D::cell(grid.clone());
    state.set_value(15, 1, 1.);
    state.set_bounds(Bounds::periodic());
    for wake_flux in [0., 2.] {
        let model = AdvectionDiffusion::uniform(&grid, [1., 0.], 0.)
            .with_scheme(AdvectionScheme::Upwind)
            .with_bounds(Bounds::periodic());
        let mut domain = TiledDomain::from_field(&state, [2, 1], model).unwrap();
        let config = domain.schedule_mut().config_mut();
        config.dt = 0.1;
        config.fine_activity = 1e-3;
        config.sleep_activity = 1e-6;
        config.sleep_after = 1;
        config.wake_flux = wake_flux;
        let report = domain.run(1);
        let result = domain.to_field();
        assert!((domain.totals().0 - 1.).abs() < 1e-14);
        assert_eq!(report.wakes > 0, wake_flux == 0.);
        assert_eq!(result.value(0, 1) > 0., wake_flux == 0.);
        assert_eq!(result.value(-1, 1), result.value(15, 1));
    }
}

#[test]
fn periodic_transfer_is_conservative_across_sleeping_bricks_3d() {
    let grid = Grid3D::new(0., 0., 0., 8., 8., 16., 8, 8, 16).unwrap();
    let mut state = Scalar3D::cell(grid.clone());
    state.set_value(1, 1, 15, 1.);
    state.set_bounds(Bounds3D::periodic());
    for wake_flux in [0., 2.] {
        let model = AdvectionDiffusion3D::uniform(&grid, [0., 0., 1.], 0.)
            .with_scheme(AdvectionScheme::Upwind)
            .with_bounds(Bounds3D::periodic());
        let mut domain = TiledDomain3D::from_field(&state, [1, 1, 2], model).unwrap();
        let config = domain.schedule_mut().config_mut();
        config.dt = 0.1;
        config.fine_activity = 1e-3;
        config.sleep_activity = 1e-6;
        config.sleep_after = 1;
        config.wake_flux = wake_flux;
        let report = domain.run(1);
        let result = domain.to_field();
        assert!((domain.totals().0 - 1.).abs() < 1e-14);
        assert_eq!(report.wakes > 0, wake_flux == 0.);
        assert_eq!(result.value(1, 1, 0) > 0., wake_flux == 0.);
        assert_eq!(result.value(1, 1, -1), result.value(1, 1, 15));
    }
}

#[test]
fn constant_interior_responds_to_prescribed_wall() {
    let grid = Grid2D::square(8., 8).unwrap();
    let mut state = Scalar2D::cell(grid.clone());
    state.set_bounds(Bounds::dirichlet(1.));
    let model =
        AdvectionDiffusion::uniform(&grid, [0., 0.], 0.1).with_scheme(AdvectionScheme::Upwind);
    let mut domain = TiledDomain::from_field(&state, [1, 1], model).unwrap();
    let config = domain.schedule_mut().config_mut();
    config.dt = 0.1;
    config.sleep_activity = 1e-6;
    config.sleep_after = 1;
    domain.run(1);
    let result = domain.to_field();
    assert!(result.value(0, 0) > 0.);
    assert_eq!(result.value(-1, 0), 2. - result.value(0, 0));
}

#[test]
fn every_scheduled_level_advances_and_counts_its_period() {
    let grid = Grid2D::new(0., 0., 32., 8., 32, 8).unwrap();
    let mut state = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, _| {
        let cell = x as usize;
        let local = cell % 8;
        [0.2, 0.04, 0.02, 0.006][cell / 8] * local.min(7 - local) as f64
    });
    state.set_bounds(Bounds::periodic());
    let model = AdvectionDiffusion::uniform(&grid, [1., 0.], 0.)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::periodic());
    let config = physis_space::schedule::ScheduleConfig {
        dt: 0.05,
        fine_activity: 0.1,
        sleep_activity: 0.,
        ..Default::default()
    };
    let mut domain = TiledDomain::from_field(&state, [4, 1], model)
        .unwrap()
        .with_buckets(config, 4);
    let report = domain.run(1);
    assert_eq!(report.work.tiles_per_bucket(), &[1, 1, 1, 1]);
    assert_eq!(report.work.bucket_steps, [8, 4, 2, 1]);
    assert_eq!(report.awake_brick_steps(), 15);
    assert_eq!(report.level_distribution(), [0.25, 0.75, 0.]);
    assert!(report.energy_drift_relative() < 1e-14);
    let result = domain.to_field();
    for i in [1, 9, 17, 25] {
        assert!(result.value(i, 0) < state.value(i, 0));
    }
}

/// A shallow checkerboard is quiet by gradient, so the activity alone would let
/// it take eight times the finest step, which diffusion cannot.
#[test]
fn a_quiet_brick_near_its_stability_limit_stays_in_a_fine_bucket() {
    let config = physis_space::schedule::ScheduleConfig {
        dt: 0.2,
        fine_activity: 1.,
        sleep_activity: 0.,
        ..Default::default()
    };
    let sign = |cells: i32| if cells % 2 == 0 { 1e-3 } else { -1e-3 };

    let grid = Grid2D::square(16., 16).unwrap();
    let mut state = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| {
        sign(x as i32 + y as i32)
    });
    state.set_bounds(Bounds::periodic());
    let model = AdvectionDiffusion::uniform(&grid, [0., 0.], 1.)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds::periodic());
    let mut domain = TiledDomain::from_field(&state, [2, 2], model)
        .unwrap()
        .with_buckets(config, 4);
    domain.run(4);
    assert!(domain.to_field().max_abs() < 1e-3);

    let config = physis_space::schedule::ScheduleConfig { dt: 0.15, ..config };
    let grid = Grid3D::cube(16., 16).unwrap();
    let mut state = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        sign(x as i32 + y as i32 + z as i32)
    });
    state.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::uniform(&grid, [0., 0., 0.], 1.)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic());
    let mut domain = TiledDomain3D::from_field(&state, [2, 2, 2], model)
        .unwrap()
        .with_buckets(config, 4);
    domain.run(4);
    assert!(domain.to_field().max_abs() < 1e-3);
}
