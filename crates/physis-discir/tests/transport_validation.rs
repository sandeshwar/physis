//! Rejection of invalid grids and mismatched staggered fields before a step.
use physis_discir::{tiled::TiledDomain, tiled3d::TiledDomain3D, *};

#[test]
fn impossible_storage_and_unrepresentable_cells_fail_at_construction() {
    assert_eq!(Grid2D::square(1., usize::MAX), Err(GridError::TooLarge));
    assert_eq!(Grid3D::cube(1., 1 << 22), Err(GridError::TooLarge));
    assert_eq!(Grid2D::square(1e-200, 2), Err(GridError::DegenerateAxis));
    assert_eq!(Grid3D::cube(1e110, 4), Err(GridError::DegenerateAxis));
    assert_eq!(
        Grid2D::new(f64::NAN, 0., 1., 1., 2, 2),
        Err(GridError::NonFinite)
    );
}

#[test]
fn reject_wrong_locations_and_nonfinite_samples_before_mutation() {
    let grid = Grid2D::square(1., 8).unwrap();
    let mut state = Scalar2D::cell(grid.clone());
    let mut model =
        AdvectionDiffusion::uniform(&grid, [0.; 2], 1.).with_scheme(AdvectionScheme::Upwind);
    let face = Scalar2D::new(grid.clone(), Location::XFace);
    assert!(model.validate(&face).is_err());
    let mut domain = TiledDomain::from_field(&state, [1, 1], model.clone()).unwrap();
    assert!(domain.set_field(&face).is_err());
    state.set_value(4, 3, f64::NAN);
    assert!(state.advance(&model, 0.01).is_err());
    assert!(domain.set_field(&state).is_err());
    assert_eq!(domain.totals().0, 0.);
    state.set_value(4, 3, 0.);
    model.velocity.y.set_value(4, 8, f64::NAN);
    assert!(model.validate(&state).is_err());
    assert!(CflControl::default().clamp_dt(0.01, &model).is_err());
    model.velocity.y = face;
    assert!(model.validate(&state).is_err());
}

#[test]
fn reject_wrong_locations_and_nonfinite_samples_in_3d() {
    let grid = Grid3D::cube(1., 8).unwrap();
    let mut state = Scalar3D::cell(grid.clone());
    let mut model =
        AdvectionDiffusion3D::uniform(&grid, [0.; 3], 1.).with_scheme(AdvectionScheme::Upwind);
    let face = Scalar3D::new(grid.clone(), Location3D::ZFace);
    assert!(model.validate(&face).is_err());
    let mut domain = TiledDomain3D::from_field(&state, [1, 1, 1], model.clone()).unwrap();
    assert!(domain.set_field(&face).is_err());
    state.set_value(1, 2, 3, f64::INFINITY);
    assert!(domain.set_field(&state).is_err());
    assert!(state.advance(&model, 0.01).is_err());
    state.set_value(1, 2, 3, 0.);
    model.velocity.z.set_value(1, 2, 8, f64::NAN);
    assert!(model.validate(&state).is_err());
    assert!(CflControl3D::default().clamp_dt(0.01, &model).is_err());
    model.velocity.z.set_value(1, 2, 8, 0.);
    model.diffusivity = face;
    assert!(model.validate(&state).is_err());
}

#[test]
fn harmonic_flux_survives_extreme_finite_conductivities() {
    let grid = Grid2D::new(0., 0., 2., 1., 2, 1).unwrap();
    let mut state = Scalar2D::cell(grid.clone());
    state.set_value(0, 0, 1.);
    for alpha in [1e-200, 1e200] {
        let model = AdvectionDiffusion::uniform(&grid, [0.; 2], alpha);
        assert_eq!(face_fluxes(&state, &model).x_at(1, 0), alpha);
    }
}
