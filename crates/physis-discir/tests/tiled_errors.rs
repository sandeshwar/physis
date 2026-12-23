//! A cut that cannot be served by the square brick store is reported, not
//! silently reshaped.

use physis_discir::tiled::{TiledDomain, TiledError};
use physis_discir::*;

fn model(grid: &Grid2D) -> AdvectionDiffusion {
    AdvectionDiffusion::uniform(grid, [0.1, 0.0], 1.0e-3).with_scheme(AdvectionScheme::Upwind)
}

#[test]
fn invalid_cuts_are_named() {
    let grid = Grid2D::square(1.0, 64).unwrap();
    assert_eq!(
        TiledDomain::new(grid.clone(), [0, 2], model(&grid)).unwrap_err(),
        TiledError::EmptyBricks
    );
    assert!(matches!(
        TiledDomain::new(grid.clone(), [3, 3], model(&grid)),
        Err(TiledError::UnevenDecomposition { .. })
    ));
    // 64x64 as 2x1 bricks gives 32x64 slabs, which the square store cannot key.
    assert!(matches!(
        TiledDomain::new(grid.clone(), [2, 1], model(&grid)),
        Err(TiledError::NonSquareBrick { .. })
    ));
    // A 24-cell side is a multiple of 8 but not a power-of-two multiple.
    let odd = Grid2D::square(1.0, 48).unwrap();
    assert!(matches!(
        TiledDomain::new(odd.clone(), [2, 2], model(&odd)),
        Err(TiledError::BrickSideNotSupported { .. })
    ));
}

#[test]
fn the_second_order_stencil_is_rejected() {
    let grid = Grid2D::square(1.0, 32).unwrap();
    let model = AdvectionDiffusion::uniform(&grid, [0.1, 0.0], 1.0e-3);
    assert_eq!(
        TiledDomain::new(grid.clone(), [2, 2], model).unwrap_err(),
        TiledError::UnsupportedScheme
    );
}

#[test]
fn a_foreign_field_cannot_be_loaded() {
    let grid = Grid2D::square(1.0, 32).unwrap();
    let mut domain = TiledDomain::new(grid.clone(), [2, 2], model(&grid)).unwrap();
    let other = Grid2D::square(2.0, 32).unwrap();
    let field = Scalar2D::cell(other);
    assert_eq!(
        domain.set_field(&field).unwrap_err(),
        TiledError::GridMismatch
    );
}
