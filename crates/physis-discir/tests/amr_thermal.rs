//! Heterogeneous thermal transport on two adjacent base bricks. Physical cell
//! widths differ from one so comparing to a dense step also checks units.
use physis_discir::amr::{AmrConfig, AmrDomain};
use physis_discir::amr3d::{AmrConfig3D, AmrDomain3D};
use physis_discir::*;

const DX: f64 = 0.5;
const DT: f64 = 0.25;

fn alpha(x: f64) -> f64 {
    if x < 8.0 * DX { 0.05 } else { 0.025 }
}

fn capacity(x: f64) -> f64 {
    if x < 8.0 * DX { 2.0 } else { 6.0 }
}

fn materials_2d() -> (Scalar2D, Scalar2D) {
    let grid = Grid2D::new(0., 0., 8., 4., 16, 8).unwrap();
    let a = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, _| alpha(x));
    let c = Scalar2D::from_fn(grid, Location::Cell, |x, _| capacity(x));
    (a, c)
}

fn materials_3d() -> (Scalar3D, Scalar3D) {
    let grid = Grid3D::new(0., 0., 0., 8., 4., 4., 16, 8, 8).unwrap();
    let a = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, _, _| alpha(x));
    let c = Scalar3D::from_fn(grid, Location3D::Cell, |x, _, _| capacity(x));
    (a, c)
}

fn initial(x: f64, y: f64, z: f64) -> f64 {
    (0.4 * x + 0.3 * y - 0.5 * z).cos() + 2.0 + f64::from(x < 8.0)
}

#[test]
fn base_level_matches_dense_heat_equation_in_2d() {
    let (mut a, mut c) = materials_2d();
    // Isolated inclusions within each brick check the material lookup on
    // every axis, including a perfectly insulating cell.
    a.set_value(3, 5, 0.);
    c.set_value(9, 1, 4.);
    let grid = a.grid().clone();
    let config = AmrConfig {
        bricks: [2, 1],
        velocity: [0.; 2],
        max_level: 0,
        dt: DT,
        ..Default::default()
    };
    let mut amr = AmrDomain::adaptive(config, |x, y| initial(x, y, 0.))
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let model = AdvectionDiffusion::from_fields(FaceVector2D::zero(&grid), a)
        .with_capacity(c)
        .with_time(TimeScheme::Euler)
        .with_bounds(Bounds::neumann());
    let mut dense = Scalar2D::from_fn(grid, Location::Cell, |x, y| initial(x / DX, y / DX, 0.));
    for _ in 0..4 {
        dense = dense.advance(&model, DT).unwrap().state;
        amr.advance();
        for j in 0..8 {
            for i in 0..16 {
                let value = amr.patch().cell_value(0, i, j).unwrap();
                let reference = dense.value(i as isize, j as isize);
                assert!(
                    (value - reference).abs() < 1e-12,
                    "({i}, {j}): {value} vs {reference}"
                );
            }
        }
    }
}

#[test]
fn base_level_matches_dense_heat_equation_in_3d() {
    let (mut a, mut c) = materials_3d();
    a.set_value(3, 5, 6, 0.);
    c.set_value(9, 1, 3, 4.);
    let grid = a.grid().clone();
    let config = AmrConfig3D {
        bricks: [2, 1, 1],
        velocity: [0.; 3],
        max_level: 0,
        dt: DT,
        ..Default::default()
    };
    let mut amr = AmrDomain3D::adaptive(config, initial)
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let model = AdvectionDiffusion3D::from_fields(FaceVector3D::zero(&grid), a)
        .with_capacity(c)
        .with_time(TimeScheme::Euler)
        .with_bounds(Bounds3D::neumann());
    let mut dense = Scalar3D::from_fn(grid, Location3D::Cell, |x, y, z| {
        initial(x / DX, y / DX, z / DX)
    });
    for _ in 0..4 {
        dense = dense.advance(&model, DT).unwrap().state;
        amr.advance();
        for k in 0..8 {
            for j in 0..8 {
                for i in 0..16 {
                    let value = amr.patch().cell_value(0, i, j, k).unwrap();
                    let reference = dense.value(i as isize, j as isize, k as isize);
                    assert!(
                        (value - reference).abs() < 1e-12,
                        "({i}, {j}, {k}): {value} vs {reference}"
                    );
                }
            }
        }
    }
}

// The hot region ends one cell before the material interface. Only the left
// brick should split, then merge once the interface has diffused. Independent
// quadrature on the base grid is exact because each material is inherited.
fn check_heat(temperatures: &[f64], volume: f64, reported: f64) {
    let mut heat = 0.0;
    let mut transferred = 0.0;
    for (index, &t) in temperatures.iter().enumerate() {
        let i = index % 16;
        let contribution = t * capacity((i as f64 + 0.5) * DX) * volume;
        heat += contribution;
        if i >= 8 {
            transferred += contribution;
        }
    }
    let initial = 7. * (temperatures.len() / 16) as f64 * 2. * volume;
    assert!(transferred > 0.0);
    assert!(
        (heat - initial).abs() < 1e-12 * initial,
        "{heat} vs {initial}"
    );
    assert!(
        (reported - initial).abs() < 1e-12 * initial,
        "{reported} vs {initial}"
    );
}

#[test]
fn heat_crosses_a_material_interface_and_survives_merge_in_2d() {
    let (a, c) = materials_2d();
    let config = AmrConfig {
        bricks: [2, 1],
        velocity: [0.; 2],
        dt: 2.0,
        refine_threshold: 0.9,
        merge_threshold: 0.8,
        ..Default::default()
    };
    let mut amr = AmrDomain::adaptive(config, |x, _| f64::from(x < 7.0))
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let report = amr.run(1);
    assert_eq!(report.splits, 1);
    assert!(report.register_traffic > 0.0);
    assert_eq!(report.register_residual, 0.0);
    assert!(report.energy_drift_relative() < 1e-12);
    check_heat(&amr.patch().restrict(0, [16, 8]), DX.powi(2), amr.energy());

    let report = amr.run(1);
    assert_eq!(report.merges, 1);
    assert!(report.energy_drift_relative() < 1e-12);
    check_heat(&amr.patch().restrict(0, [16, 8]), DX.powi(2), amr.energy());
}

#[test]
fn heat_crosses_a_material_interface_and_survives_merge_in_3d() {
    let (a, c) = materials_3d();
    let config = AmrConfig3D {
        bricks: [2, 1, 1],
        velocity: [0.; 3],
        dt: 2.0,
        refine_threshold: 0.9,
        merge_threshold: 0.8,
        ..Default::default()
    };
    let mut amr = AmrDomain3D::adaptive(config, |x, _, _| f64::from(x < 7.0))
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let report = amr.run(1);
    assert_eq!(report.splits, 1);
    assert!(report.register_traffic > 0.0);
    assert_eq!(report.register_residual, 0.0);
    assert!(report.energy_drift_relative() < 1e-12);
    check_heat(
        &amr.patch().restrict(0, [16, 8, 8]),
        DX.powi(3),
        amr.energy(),
    );

    let report = amr.run(1);
    assert_eq!(report.merges, 1);
    assert!(report.energy_drift_relative() < 1e-12);
    check_heat(
        &amr.patch().restrict(0, [16, 8, 8]),
        DX.powi(3),
        amr.energy(),
    );
}

// A constant temperature has no residual at an insulated wall. A one-degree
// jump between bricks must still register on both sides of the interface.
fn check_residuals(residuals: impl Iterator<Item = f64>, level: u8, affected: usize) {
    let nonzero: Vec<_> = residuals.filter(|value| *value != 0.0).collect();
    assert_eq!(nonzero.len(), affected, "{nonzero:?}");
    let expected = 0.48 * 4_f64.powi(i32::from(level)); // harmonic mean of 0.4 and 0.6, divided by h²
    for residual in nonzero {
        assert!(
            (residual - expected).abs() < 1e-12,
            "{residual} vs {expected}"
        );
    }
}

#[test]
fn insulated_2d_residuals_distinguish_walls_from_brick_interfaces() {
    let (a, c) = materials_2d();
    let config = AmrConfig {
        bricks: [2, 1],
        velocity: [0.; 2],
        indicator: physis_discir::amr::Indicator::FluxResidual,
        ..Default::default()
    };
    for level in [0, 1] {
        for jump in [false, true] {
            let amr = AmrDomain::uniform(config, level, |x, _| 300. + f64::from(jump && x < 8.))
                .unwrap()
                .with_thermal_fields(&a, &c)
                .unwrap();
            let affected = if jump { 2 << level } else { 0 };
            check_residuals(amr.indicators().into_values(), level, affected);
        }
    }
}

#[test]
fn insulated_3d_residuals_distinguish_walls_from_brick_interfaces() {
    let (a, c) = materials_3d();
    let config = AmrConfig3D {
        bricks: [2, 1, 1],
        velocity: [0.; 3],
        indicator: physis_discir::amr3d::Indicator::FluxResidual,
        ..Default::default()
    };
    for level in [0, 1] {
        for jump in [false, true] {
            let amr =
                AmrDomain3D::uniform(config, level, |x, _, _| 300. + f64::from(jump && x < 8.))
                    .unwrap()
                    .with_thermal_fields(&a, &c)
                    .unwrap();
            let affected = if jump { 2 << (2 * level) } else { 0 };
            check_residuals(amr.indicators().into_values(), level, affected);
        }
    }
}

#[test]
fn advected_boundary_heat_agrees_with_dense_neumann_transport() {
    let (a, c) = materials_2d();
    let grid = a.grid().clone();
    let config = AmrConfig {
        bricks: [2, 1],
        velocity: [0.2, 0.],
        max_level: 0,
        dt: DT,
        ..Default::default()
    };
    let mut amr = AmrDomain::adaptive(config, |_, _| 300.)
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let model = AdvectionDiffusion::from_fields(FaceVector2D::uniform(&grid, [0.2 * DX, 0.]), a)
        .with_capacity(c)
        .with_scheme(AdvectionScheme::Upwind)
        .with_time(TimeScheme::Euler)
        .with_bounds(Bounds::neumann());
    let dense = Scalar2D::constant(grid, Location::Cell, 300.)
        .advance(&model, DT)
        .unwrap()
        .state;
    let report = amr.run(1);
    // Physical inlet and outlet areas are 4 m². Downstream material
    // carries three times as much heat at the same temperature.
    let expected = 0.2 * DX * DT * 4. * 300. * (2. - 6.);
    assert!((report.boundary_heat - expected).abs() < 1e-12);
    assert!(report.energy_drift_relative() < 1e-13);
    for i in 0..16 {
        assert!(
            (amr.patch().cell_value(0, i, 0).unwrap() - dense.value(i as isize, 0)).abs() < 1e-12
        );
    }

    let (a, c) = materials_3d();
    let config = AmrConfig3D {
        bricks: [2, 1, 1],
        velocity: [0.2, 0., 0.],
        max_level: 0,
        dt: DT,
        ..Default::default()
    };
    let mut amr = AmrDomain3D::adaptive(config, |_, _, _| 300.)
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let report = amr.run(1);
    assert!((report.boundary_heat - expected * 4.).abs() < 1e-12);
    assert!(report.energy_drift_relative() < 1e-13);
    for i in 0..16 {
        assert!(
            (amr.patch().cell_value(0, i, 0, 0).unwrap() - dense.value(i as isize, 0)).abs()
                < 1e-12
        );
    }
}

#[test]
fn manual_thermal_interval_includes_pending_interface_heat() {
    let (a, c) = materials_2d();
    let config = AmrConfig {
        bricks: [2, 1],
        velocity: [0.; 2],
        dt: 2.,
        refine_threshold: 0.9,
        ..Default::default()
    };
    let mut amr = AmrDomain::adaptive(config, |x, _| f64::from(x < 7.))
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let start = amr.energy();
    amr.adapt();
    amr.advance();
    assert!(amr.patch().stats().register_traffic > 0.);
    assert!((amr.energy() - start).abs() < 1e-12);
    assert_eq!(amr.run(0).energy_drift(), 0.);
}

// Only the brick downstream of x=8 sees the front and splits. A uniform
// plateau at the interface must stay uniform through both fine substeps.
#[test]
fn a_coarse_upstream_cell_feeds_both_fine_ticks_at_its_old_temperature() {
    let (base, _) = materials_2d();
    let grid = base.grid();
    let a = Scalar2D::constant(grid.clone(), Location::Cell, 0.);
    let c = Scalar2D::constant(grid.clone(), Location::Cell, 2.);
    let config = AmrConfig {
        bricks: [2, 1],
        velocity: [1., 0.],
        dt: 1.,
        refine_threshold: 0.5,
        ..Default::default()
    };
    let mut amr = AmrDomain::adaptive(config, |x, _| 300. + f64::from(x > 13.))
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let report = amr.run(1);
    assert_eq!(report.splits, 1);
    assert!(report.energy_drift_relative() < 1e-13);
    for i in 0..12 {
        assert_eq!(amr.patch().average_cell(0, i, 3), Some(300.), "x = {i}");
    }
}

#[test]
fn a_uniform_plateau_crosses_the_3d_refinement_boundary_in_reverse() {
    let (base, _) = materials_3d();
    let grid = base.grid();
    let a = Scalar3D::constant(grid.clone(), Location3D::Cell, 0.);
    let c = Scalar3D::constant(grid.clone(), Location3D::Cell, 2.);
    let config = AmrConfig3D {
        bricks: [2, 1, 1],
        velocity: [-1., 0., 0.],
        dt: 1.,
        refine_threshold: 0.5,
        ..Default::default()
    };
    let mut amr = AmrDomain3D::adaptive(config, |x, _, _| 300. + f64::from(x < 3.))
        .unwrap()
        .with_thermal_fields(&a, &c)
        .unwrap();
    let report = amr.run(1);
    assert_eq!(report.splits, 1);
    assert!(report.energy_drift_relative() < 1e-13);
    for i in 4..16 {
        assert_eq!(amr.patch().average_cell(0, i, 3, 3), Some(300.), "x = {i}");
    }
}
