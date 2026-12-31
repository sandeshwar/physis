//! What crosses an inlet is the prescribed value, not the value of the first
//! cell or of its mirror ghost.

use physis_discir::flow::{FlowBounds, FlowConfig, IncompressibleFlow};
use physis_discir::flow3d::{FlowBounds3D, FlowConfig3D, IncompressibleFlow3D};
use physis_discir::tiled::TiledDomain;
use physis_discir::tiled3d::TiledDomain3D;
use physis_discir::*;

const SCHEMES: [AdvectionScheme; 3] = [
    AdvectionScheme::Upwind,
    AdvectionScheme::SecondOrderUpwind,
    AdvectionScheme::LimitedSecondOrderUpwind,
];

/// Largest change of the steady solution `T = T0 + x` of `u T' = u` over one
/// step, relative to the source, with the flow entering at `x = 0` (or, for a
/// negative speed, at `x = 1`).
fn linear_profile_error(speed: f64, scheme: AdvectionScheme) -> f64 {
    let n = 8;
    let grid = Grid2D::square(1., n).unwrap();
    let exact = |x: f64| 2. + x * speed.signum();
    let mut bounds = Bounds::neumann();
    if speed > 0. {
        bounds.left = Bc::Dirichlet(exact(0.));
    } else {
        bounds.right = Bc::Dirichlet(exact(1.));
    }
    let mut state = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, _| exact(x));
    state.set_bounds(bounds);
    let model = AdvectionDiffusion::uniform(&grid, [speed, 0.], 0.).with_scheme(scheme);
    let fluxes = face_fluxes(&state, &model);
    // Leave out the last cell, whose outflow face has no gradient behind it.
    (0..n - 1)
        .map(|i| if speed > 0. { i } else { n - 1 - i })
        .map(|i| (fluxes.x_at(i + 1, 3) - fluxes.x_at(i, 3)) / grid.dx() / speed.abs() - 1.)
        .fold(0., |worst: f64, error| worst.max(error.abs()))
}

#[test]
fn a_linear_profile_is_advected_exactly_from_the_inlet() {
    for speed in [1., -1.] {
        for scheme in [
            AdvectionScheme::SecondOrderUpwind,
            AdvectionScheme::LimitedSecondOrderUpwind,
        ] {
            let error = linear_profile_error(speed, scheme);
            assert!(error < 1e-12, "speed {speed}, {scheme:?}: {error:e}");
        }
    }
}

#[test]
fn the_flux_through_every_inlet_is_the_prescribed_one() {
    let grid = Grid2D::square(1., 8).unwrap();
    let mut state = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| x * x - 3. * y);
    state.set_bounds(Bounds::dirichlet(5.));
    let grid3 = Grid3D::cube(1., 8).unwrap();
    let mut state3 = Scalar3D::from_fn(grid3.clone(), Location3D::Cell, |x, y, z| x - 3. * y * z);
    state3.set_bounds(Bounds3D::dirichlet(5.));
    for speed in [0.5, -0.5] {
        let face = if speed > 0. { 0 } else { 8 };
        for scheme in SCHEMES {
            let model = AdvectionDiffusion::uniform(&grid, [speed; 2], 0.).with_scheme(scheme);
            let fluxes = face_fluxes(&state, &model);
            let model = AdvectionDiffusion3D::uniform(&grid3, [speed; 3], 0.).with_scheme(scheme);
            let fluxes3 = face_fluxes3d(&state3, &model);
            for index in 0..8 {
                assert_eq!(fluxes.x_at(face, index), 5. * speed);
                assert_eq!(fluxes.y_at(index, face), 5. * speed);
                assert_eq!(fluxes3.x_at(face, index, 3), 5. * speed);
                assert_eq!(fluxes3.y_at(index, face, 3), 5. * speed);
                assert_eq!(fluxes3.z_at(index, 3, face), 5. * speed);
            }
        }
    }
}

#[test]
fn tiled_inlets_match_the_dense_solver() {
    let config = physis_space::schedule::ScheduleConfig {
        dt: 0.01,
        fine_activity: 0.,
        sleep_activity: 0.,
        ..Default::default()
    };
    for speed in [0.5, -0.5] {
        let grid = Grid2D::square(1., 16).unwrap();
        let mut state = Scalar2D::from_fn(grid.clone(), Location::Cell, |x, y| x * x - 3. * y);
        state.set_bounds(Bounds::dirichlet(5.));
        let model = AdvectionDiffusion::uniform(&grid, [speed, 0.5 * speed], 1e-3)
            .with_scheme(AdvectionScheme::Upwind)
            .with_time(TimeScheme::Euler);
        let mut domain = TiledDomain::from_field(&state, [2, 2], model.clone())
            .unwrap()
            .with_buckets(config, 2);
        domain.run(1);
        let mut dense = state;
        for _ in 0..2 {
            dense = dense.advance(&model, config.dt).unwrap().state;
        }
        let tiled = domain.to_field();
        for (i, j) in grid.iter_cells() {
            let (i, j) = (i as isize, j as isize);
            assert!((tiled.value(i, j) - dense.value(i, j)).abs() < 1e-12);
        }

        let grid = Grid3D::cube(1., 16).unwrap();
        let mut state = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| x - 3. * y * z);
        state.set_bounds(Bounds3D::dirichlet(5.));
        let model = AdvectionDiffusion3D::uniform(&grid, [speed, 0.5 * speed, -speed], 1e-3)
            .with_scheme(AdvectionScheme::Upwind)
            .with_time(TimeScheme::Euler);
        let mut domain = TiledDomain3D::from_field(&state, [2, 2, 2], model.clone())
            .unwrap()
            .with_buckets(config, 2);
        domain.run(1);
        let mut dense = state;
        for _ in 0..2 {
            dense = dense.advance(&model, config.dt).unwrap().state;
        }
        let tiled = domain.to_field();
        for k in 0..16 {
            for j in 0..16 {
                for i in 0..16 {
                    assert!((tiled.value(i, j, k) - dense.value(i, j, k)).abs() < 1e-12);
                }
            }
        }
    }
}

/// `u = U (1 + a x)`, `v = -a U y` has `(u . grad) u = a U u` along the axis.
/// The prediction next to the inlet must feel it as it does in the interior.
#[test]
fn momentum_next_to_the_inlet_is_advected() {
    let (n, rate, dt) = (16, 0.5, 1e-3);
    let grid = Grid2D::square(1., n).unwrap();
    let config = FlowConfig::new(1e-12)
        .with_bounds(FlowBounds::inflow_outflow())
        .with_inflow_velocity(1.);
    let mut flow = IncompressibleFlow::new(grid.clone(), config).unwrap();
    flow.set_velocity_fn(|x, y| [1. + rate * x, -rate * y]);
    let next = flow
        .predict_velocity(&CflControl::default(), dt, None, None)
        .unwrap();
    let grid3 = Grid3D::cube(1., n).unwrap();
    let config = FlowConfig3D::new(1e-12)
        .with_bounds(FlowBounds3D::inflow_outflow())
        .with_inflow_velocity(1.);
    let mut flow3 = IncompressibleFlow3D::new(grid3, config).unwrap();
    flow3.set_velocity_fn(|x, y, _| [1. + rate * x, -rate * y, 0.]);
    let next3 = flow3
        .predict_velocity(&CflControl3D::default(), dt, None, None)
        .unwrap();
    for i in 1..4 {
        let u = flow.velocity().x_at(i, 8);
        let exact = -rate * u;
        let got = (next.velocity.x_at(i, 8) - u) / next.dt;
        let got3 = (next3.velocity.x_at(i, 8, 8) - u) / next3.dt;
        println!("face {i}: {got} and {got3}, exact {exact}");
        assert!(
            (got / exact - 1.).abs() < 0.04,
            "2D face {i}: {got} vs {exact}"
        );
        assert!(
            (got3 / exact - 1.).abs() < 0.04,
            "3D face {i}: {got3} vs {exact}"
        );
    }
}
