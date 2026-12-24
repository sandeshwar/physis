//! Coarse 3D solves with effective coefficients measured against fine truth.

use physis_scale::coarse3d::Model3;
use physis_scale::field3d::FineField3D;
use physis_scale::grid::Edge;
use physis_scale::grid3d::{IsotropicProblem3, Sides3, Solution3, relative_l2_3d};

fn fine_reference(fine: &FineField3D) -> Solution3 {
    IsotropicProblem3::new(fine)
        .solve(Sides3 {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides3::default()
        })
        .unwrap()
}

#[test]
fn coarse_solve_is_exact_for_a_uniform_medium() {
    // With uniform k the exact answer is u = x, so any error is the coarse
    // solver rather than the upscaling. This pins the 3D discretisation.
    let fine = FineField3D::constant(16, 16, 16, 2.0).unwrap();
    let model = Model3::new(fine.clone(), 4).unwrap();
    let coarse = model.coarse_only().unwrap();
    let reference = fine_reference(&fine);
    let (nx, ny, nz) = coarse_shape(&coarse);
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let exact = (i as f64 + 0.5) / nx as f64;
                assert!(
                    (coarse.at(i, j, k) - exact).abs() < 1e-9,
                    "cell ({i},{j},{k}) = {:.12}, exact {:.12}",
                    coarse.at(i, j, k),
                    exact
                );
            }
        }
    }
    let err = relative_l2_3d(&coarse, &reference, 4);
    assert!(err < 1e-10, "uniform medium l2 {err:.3e}");
}

fn coarse_shape(solution: &Solution3) -> (usize, usize, usize) {
    (solution.nx(), solution.ny(), solution.nz())
}

#[test]
fn l2_error_shrinks_as_the_scale_ratio_grows() {
    // Hold the macro grid (8^3) and fine sampling (32^3) fixed, and grow the
    // ratio of coarse cell to correlation length from H/l = 4 to H/l = 16 by
    // shrinking the correlation length. With more structure inside each block
    // the periodic tensor is statistically representative and the coarse
    // solve tracks the fine truth more closely.
    let n = 32usize;
    let macro_grid = 8usize;
    let ratio = n / macro_grid;
    let ratios = [4.0f64, 16.0f64];
    let mut errors = [0.0f64; 2];
    for (slot, &scale_ratio) in ratios.iter().enumerate() {
        let correlation = macro_grid as f64 / scale_ratio;
        let fine = FineField3D::lognormal(n, n, n, correlation, 1.0, 7).unwrap();
        let reference = fine_reference(&fine);
        let model = Model3::new(fine, ratio).unwrap();
        let coarse = model.coarse_only().unwrap();
        errors[slot] = relative_l2_3d(&coarse, &reference, ratio);
        println!(
            "scale ratio H/l = {scale_ratio}: correlation {correlation} fine cells, \
             coarse l2 = {:.4e}",
            errors[slot]
        );
    }
    assert!(
        errors[1] < errors[0] / 1.5,
        "coarse l2 must shrink with scale separation: {:.4e} at ratio 4 vs {:.4e} at ratio 16",
        errors[0],
        errors[1]
    );
}

#[test]
fn effective_tensors_respect_each_block_bounds() {
    let fine = FineField3D::lognormal(16, 16, 16, 2.0, 1.0, 11).unwrap();
    let model = Model3::new(fine, 4).unwrap();
    let (nx, ny, nz) = model.coarse_shape();
    assert_eq!((nx, ny, nz), (4, 4, 4));
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let index = model.flat_index((i, j, k));
                model.bounds()[index]
                    .check(&model.effective_tensors()[index], 1e-12)
                    .unwrap_or_else(|err| panic!("block ({i},{j},{k}): {err}"));
            }
        }
    }
}
