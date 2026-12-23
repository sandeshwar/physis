//! Coarse solves with effective coefficients measured against the fine truth.

use physis_scale::field::FineField;
use physis_scale::grid::{Edge, IsotropicProblem, Sides};
use physis_scale::zoom::{Model, relative_l2};

fn straight_flow(nx: usize) -> physis_scale::grid::Solution {
    IsotropicProblem::new(&FineField::constant(nx, nx, 1.0).unwrap())
        .solve(Sides {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides::default()
        })
        .unwrap()
}

#[test]
fn coarse_solve_is_exact_for_a_uniform_medium() {
    // With a uniform k the exact answer is u = x, so any error here is the
    // coarse solver, not the upscaling. This pins the discretisation.
    let fine = FineField::constant(256, 256, 2.0).unwrap();
    let model = Model::new(fine.clone(), 16).unwrap();
    let coarse = model.coarse_only().unwrap();
    let reference = IsotropicProblem::new(&fine)
        .solve(Sides {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides::default()
        })
        .unwrap();
    for j in 0..coarse.ny() {
        for i in 0..coarse.nx() {
            let exact = (i as f64 + 0.5) / coarse.nx() as f64;
            assert!((coarse.at(i, j) - exact).abs() < 1e-9);
        }
    }
    let err = relative_l2(&coarse, &reference, 16);
    assert!(err < 1e-10, "uniform medium l2 {err:.3e}");
}

#[test]
fn l2_error_shrinks_as_the_scale_ratio_grows() {
    // One macro grid (16 x 16) and one fine sampling (256 x 256); the scale
    // ratio is coarse cell / correlation length. With H/l = 4 the cell problem
    // sees one structure per block and the derived law is rough; with H/l = 16
    // the block is statistically representative and the coarse solve tracks the
    // fine truth much more closely.
    let nx = 256usize;
    let macro_grid = 16usize;
    let ratios = [4.0f64, 16.0f64];
    let mut errors = [0.0f64; 2];
    for (slot, &scale_ratio) in ratios.iter().enumerate() {
        let correlation = macro_grid as f64 / scale_ratio;
        let fine = FineField::lognormal(nx, nx, correlation, 1.0, 7).unwrap();
        let reference = IsotropicProblem::new(&fine)
            .solve(Sides {
                west: Edge::Dirichlet(0.0),
                east: Edge::Dirichlet(1.0),
                ..Sides::default()
            })
            .unwrap();
        let model = Model::new(fine, nx / macro_grid).unwrap();
        let coarse = model.coarse_only().unwrap();
        errors[slot] = relative_l2(&coarse, &reference, nx / macro_grid);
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
fn grid_ratio_trade_off_is_measured_not_hidden() {
    // The other direction, reported so the ADR can be honest about it: at a
    // fixed medium, making the coarse cell larger than the microstructure loses
    // detail the fine reference carries, so the pointwise error grows even
    // though the effective flux improves. Both numbers are printed by the
    // suite and quoted in ADR 0010.
    let fine = FineField::lognormal(128, 128, 4.0, 1.0, 7).unwrap();
    let reference = IsotropicProblem::new(&fine)
        .solve(Sides {
            west: Edge::Dirichlet(0.0),
            east: Edge::Dirichlet(1.0),
            ..Sides::default()
        })
        .unwrap();
    let mut errors = [0.0f64; 2];
    for (slot, ratio) in [4usize, 16].into_iter().enumerate() {
        let model = Model::new(fine.clone(), ratio).unwrap();
        errors[slot] = relative_l2(&model.coarse_only().unwrap(), &reference, ratio);
        println!(
            "fixed medium, grid ratio {ratio}: coarse l2 = {:.4e}",
            errors[slot]
        );
    }
    assert!(errors[0] > 0.0 && errors[1] > 0.0);
    let _ = straight_flow(8);
}
