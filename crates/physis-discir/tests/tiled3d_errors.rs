//! A 3D cut that cannot be served by the cubic brick store is reported, not
//! silently reshaped.

use physis_discir::tiled3d::{TiledDomain3D, TiledError3D};
use physis_discir::*;

fn model(grid: &Grid3D) -> AdvectionDiffusion3D {
    AdvectionDiffusion3D::uniform(grid, [0.1, 0.0, 0.0], 1.0e-3)
        .with_scheme(AdvectionScheme::Upwind)
}

#[test]
fn invalid_cuts_are_named() {
    let grid = Grid3D::cube(1.0, 32).unwrap();
    assert_eq!(
        TiledDomain3D::new(grid.clone(), [0, 2, 2], model(&grid)).unwrap_err(),
        TiledError3D::EmptyBricks
    );
    assert!(matches!(
        TiledDomain3D::new(grid.clone(), [3, 3, 3], model(&grid)),
        Err(TiledError3D::UnevenDecomposition { .. })
    ));
    // 32x32x32 as 2x1x1 bricks gives 16x32x32 slabs, which the cubic store
    // cannot key.
    assert!(matches!(
        TiledDomain3D::new(grid.clone(), [2, 1, 1], model(&grid)),
        Err(TiledError3D::NonCubicBrick { .. })
    ));
    // A 24-cell side is a multiple of 8 but not a power-of-two multiple.
    let odd = Grid3D::cube(1.0, 48).unwrap();
    assert!(matches!(
        TiledDomain3D::new(odd.clone(), [2, 2, 2], model(&odd)),
        Err(TiledError3D::BrickSideNotSupported { .. })
    ));
}

#[test]
fn the_second_order_stencil_is_rejected() {
    let grid = Grid3D::cube(1.0, 16).unwrap();
    let model = AdvectionDiffusion3D::uniform(&grid, [0.1, 0.0, 0.0], 1.0e-3)
        .with_scheme(AdvectionScheme::SecondOrderUpwind);
    assert_eq!(
        TiledDomain3D::new(grid.clone(), [2, 2, 2], model).unwrap_err(),
        TiledError3D::UnsupportedScheme
    );
}

#[test]
fn a_foreign_field_cannot_be_loaded() {
    let grid = Grid3D::cube(1.0, 16).unwrap();
    let mut domain = TiledDomain3D::new(grid.clone(), [2, 2, 2], model(&grid)).unwrap();
    let other = Grid3D::cube(2.0, 16).unwrap();
    let field = Scalar3D::cell(other);
    assert_eq!(
        domain.set_field(&field).unwrap_err(),
        TiledError3D::GridMismatch
    );
}
