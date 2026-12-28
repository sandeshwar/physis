//! 3D tensor algebra, the eigenvalue bounds check and the coarse-model
//! argument edges that the steady zoom has to reject.

use physis_scale::coarse3d::{Model3, ModelError3};
use physis_scale::field3d::FineField3D;
use physis_scale::tensor3d::{
    Bounds3, eigenvalues3, isotropic3, max_abs_diff3, max_abs3, mul_vec3, symmetrise3,
};
use physis_scale::zoom3d::{ZoomConfig3, level_for3};

fn assert_eigenvalues(matrix: [[f64; 3]; 3], expected: [f64; 3]) {
    let got = eigenvalues3(&matrix);
    for (actual, want) in got.iter().zip(expected) {
        assert!(
            (actual - want).abs() < 1e-10 * want.abs().max(1.0),
            "eigenvalues {got:?}, expected {expected:?} for {matrix:?}"
        );
    }
    // Similarity invariants: trace and the Frobenius norm are preserved.
    let trace = matrix[0][0] + matrix[1][1] + matrix[2][2];
    assert!((got[0] + got[1] + got[2] - trace).abs() < 1e-10 * trace.abs().max(1.0));
    let frobenius: f64 = matrix.iter().flatten().map(|v| v * v).sum();
    let spectral: f64 = got.iter().map(|v| v * v).sum();
    assert!((spectral - frobenius).abs() < 1e-10 * frobenius.max(1.0));
}

#[test]
fn eigenvalues3_are_sorted_and_hit_both_jacobi_rotation_signs() {
    assert_eigenvalues(
        [[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]],
        [1.0, 2.0, 3.0],
    );
    // Positive tau: the larger diagonal entry is second.
    assert_eigenvalues(
        [[2.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 5.0]],
        [1.0, 3.0, 5.0],
    );
    // Negative tau: the larger diagonal entry is first.
    assert_eigenvalues(
        [[4.0, 2.0, 0.0], [2.0, 1.0, 0.0], [0.0, 0.0, 3.0]],
        [0.0, 3.0, 5.0],
    );
    // Repeated eigenvalues and a fully coupled symmetric spectrum.
    assert_eigenvalues(
        [[1.5, 0.5, 0.5], [0.5, 1.5, 0.5], [0.5, 0.5, 1.5]],
        [1.0, 1.0, 2.5],
    );
}

#[test]
fn symmetrise3_keeps_the_diagonal_and_averages_the_off_diagonals() {
    let raw = [[1.0, 2.0, 4.0], [0.0, 2.0, 6.0], [8.0, 0.0, 3.5]];
    let sym = symmetrise3(raw);
    assert_eq!(sym[0][0], 1.0);
    assert_eq!(sym[1][1], 2.0);
    assert_eq!(sym[2][2], 3.5);
    assert_eq!((sym[0][1], sym[1][0]), (1.0, 1.0));
    assert_eq!((sym[0][2], sym[2][0]), (6.0, 6.0));
    assert_eq!((sym[1][2], sym[2][1]), (3.0, 3.0));
    assert_eq!(symmetrise3(sym), sym, "symmetrising is idempotent");

    // mul_vec3 is the row product K g.
    let gradient = [1.0, 2.0, -1.0];
    let product = mul_vec3(&sym, gradient);
    for row in 0..3 {
        let expected =
            sym[row][0] * gradient[0] + sym[row][1] * gradient[1] + sym[row][2] * gradient[2];
        assert!((product[row] - expected).abs() < 1e-12);
    }
    assert_eq!(
        mul_vec3(&isotropic3(2.5), [1.0, -2.0, 4.0]),
        [2.5, -5.0, 10.0]
    );

    assert_eq!(
        max_abs3(&[[-7.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]]),
        7.0
    );
    let a = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
    let b = [[1.0, 0.0, 0.0], [0.0, 2.0, 4.5], [0.0, 0.0, 3.0]];
    assert_eq!(max_abs_diff3(&a, &b), 4.5);
    assert_eq!(max_abs_diff3(&a, &a), 0.0);
}

#[test]
fn bounds3_check_uses_eigenvalues_and_a_relative_tolerance() {
    let bounds = Bounds3 {
        arithmetic: 3.0,
        harmonic: 1.0,
    };
    assert!(bounds.check(&isotropic3(2.0), 1e-12).is_ok());
    // Exact bounds are admissible; a hair outside is not.
    assert!(bounds.check(&isotropic3(1.0), 0.0).is_ok());
    assert!(bounds.check(&isotropic3(3.0), 0.0).is_ok());
    assert!(bounds.check(&isotropic3(0.999), 0.0).is_err());
    assert!(bounds.check(&isotropic3(3.001), 0.0).is_err());
    // The tolerance widens the band by a relative fraction of each bound.
    assert!(bounds.check(&isotropic3(0.985), 0.02).is_ok());
    assert!(bounds.check(&isotropic3(0.975), 0.02).is_err());
    assert!(bounds.check(&isotropic3(3.025), 0.01).is_ok());
    assert!(bounds.check(&isotropic3(3.035), 0.01).is_err());

    // An anisotropic tensor is judged by its eigenvalues: this one has an
    // off-diagonal coupling but every eigenvalue inside [1, 3].
    let inside = [[2.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 2.0]];
    let eigenvalues = eigenvalues3(&inside);
    assert!(
        eigenvalues[0] > 1.0 && eigenvalues[2] < 3.0,
        "eigenvalues {eigenvalues:?}"
    );
    assert!(bounds.check(&inside, 1e-12).is_ok());

    // ...and this one has a diagonal of 2.0 yet eigenvalues 0.5 and 3.5, so a
    // check that only looked at the diagonal would wrongly accept it.
    let outside = [[2.0, 1.5, 0.0], [1.5, 2.0, 0.0], [0.0, 0.0, 2.0]];
    assert!(outside.iter().enumerate().all(|(i, row)| row[i] == 2.0));
    assert!(bounds.check(&outside, 1e-12).is_err());
}

#[test]
fn bounds3_of_a_field_is_its_arithmetic_and_harmonic_mean() {
    let constant = FineField3D::constant(4, 4, 4, 2.5).unwrap();
    let bounds = Bounds3::of(&constant);
    assert!((bounds.arithmetic - 2.5).abs() < 1e-12);
    assert!((bounds.harmonic - 2.5).abs() < 1e-12);

    // Half the cells at 1.0, half at 4.0: arithmetic 2.5, harmonic 1.6.
    let mut values = vec![4.0; 4 * 4 * 4];
    values[..32].fill(1.0);
    let mixed = FineField3D::new(4, 4, 4, values).unwrap();
    let bounds = Bounds3::of(&mixed);
    assert!((bounds.arithmetic - 2.5).abs() < 1e-12);
    assert!((bounds.harmonic - 1.6).abs() < 1e-12);
    assert!(bounds.harmonic < bounds.arithmetic);
}

#[test]
fn level_for3_recognises_only_the_brick_sides() {
    assert_eq!(level_for3(8), Some(0));
    assert_eq!(level_for3(16), Some(1));
    assert_eq!(level_for3(32), Some(2));
    assert_eq!(level_for3(64), Some(3));
    for ratio in [0usize, 1, 4, 12, 24, 128] {
        assert_eq!(level_for3(ratio), None, "ratio {ratio} is not a brick");
    }
}

#[test]
fn model3_zoom_rejects_bad_config_ratios_and_out_of_range_cells() {
    let fine = FineField3D::constant(16, 16, 16, 1.0).unwrap();
    // The coarse builder only needs an exact partition.
    assert_eq!(
        Model3::new(fine.clone(), 0).err(),
        Some(ModelError3::Shape {
            fine: (16, 16, 16),
            ratio: 0
        })
    );
    assert_eq!(
        Model3::new(fine.clone(), 5).err(),
        Some(ModelError3::Shape {
            fine: (16, 16, 16),
            ratio: 5
        })
    );

    // A ratio that divides the field but is not a tile cannot be zoomed.
    let model = Model3::new(fine.clone(), 4).unwrap();
    assert_eq!(level_for3(4), None);
    let unsupported = model.zoom(
        &ZoomConfig3 {
            ratio: 4,
            ..ZoomConfig3::default()
        },
        &[(0, 0, 0)],
    );
    assert_eq!(unsupported.err(), Some(ModelError3::UnsupportedRatio(4)));

    let model = Model3::new(fine, 8).unwrap();
    for relaxation in [0.0, -0.5, 1.5] {
        let bad = model.zoom(
            &ZoomConfig3 {
                relaxation,
                ..ZoomConfig3::default()
            },
            &[(0, 0, 0)],
        );
        assert_eq!(
            bad.err(),
            Some(ModelError3::BadConfig),
            "relaxation {relaxation}"
        );
    }
    let mismatch = model.zoom(
        &ZoomConfig3 {
            ratio: 16,
            ..ZoomConfig3::default()
        },
        &[(0, 0, 0)],
    );
    assert_eq!(mismatch.err(), Some(ModelError3::BadConfig));

    // The 16^3 field yields a 2x2x2 coarse grid.
    let out_of_range = model.zoom(&ZoomConfig3::default(), &[(2, 0, 0)]);
    assert_eq!(
        out_of_range.err(),
        Some(ModelError3::CellOutOfRange {
            cell: (2, 0, 0),
            coarse: (2, 2, 2)
        })
    );
}

#[test]
fn bounds_reject_non_finite_tensors() {
    use physis_scale::tensor::Bounds;

    let bounds2 = Bounds {
        arithmetic: 2.0,
        harmonic: 1.0,
    };
    assert!(bounds2.check(&[[f64::NAN, 0.0], [0.0, 1.5]], 0.0).is_err());
    assert!(
        bounds2
            .check(&[[f64::INFINITY, 0.0], [0.0, 1.5]], 0.0)
            .is_err()
    );

    let bounds3 = Bounds3 {
        arithmetic: 2.0,
        harmonic: 1.0,
    };
    assert!(bounds3.check(&isotropic3(f64::NAN), 0.0).is_err());
    assert!(bounds3.check(&isotropic3(f64::INFINITY), 0.0).is_err());
}

#[test]
fn harmonic_helpers_avoid_overflow_and_underflow() {
    let fns = [
        physis_scale::cell::harmonic_pair,
        physis_scale::grid::harmonic,
        physis_scale::grid3d::harmonic,
    ];
    for h in fns {
        assert_eq!(h(0.0, 0.0), 0.0);
        assert_eq!(h(0.0, 10.0), 0.0);
        assert!((h(1.0, 4.0) - 1.6).abs() < 1e-15);
        assert_eq!(h(f64::MAX, f64::MAX), f64::MAX);
        assert!((h(1e-300, 1e300) - 2e-300).abs() < 1e-314);
    }
}

#[test]
fn single_cell_axis_gradients_return_zero() {
    use physis_scale::grid::{Edge, Sides, Steady};
    use physis_scale::grid3d::{Sides3, Steady3};
    use physis_scale::tensor::isotropic;

    let k2 = [isotropic(1.0)];
    let sol2 = Steady::new(
        1,
        1,
        1.0,
        &k2,
        Sides {
            west: Edge::Dirichlet(1.0),
            east: Edge::Dirichlet(1.0),
            south: Edge::Neumann,
            north: Edge::Neumann,
        },
    )
    .solve()
    .unwrap();
    assert_eq!(sol2.gradient(0, 0), [0.0, 0.0]);

    let k3 = [isotropic3(1.0)];
    let sol3 = Steady3::new(
        1,
        1,
        1,
        1.0,
        &k3,
        Sides3 {
            west: Edge::Dirichlet(1.0),
            east: Edge::Dirichlet(1.0),
            south: Edge::Neumann,
            north: Edge::Neumann,
            bottom: Edge::Neumann,
            top: Edge::Neumann,
        },
    )
    .solve()
    .unwrap();
    assert_eq!(sol3.gradient(0, 0, 0), [0.0, 0.0, 0.0]);
}

#[test]
fn cg_reports_actual_iteration_on_early_break() {
    let (_, report) = physis_scale::linalg::cg(
        1,
        |_x, y| y[0] = -1.0,
        &[1.0],
        &[1.0],
        1e-12,
        10,
    );
    assert!(!report.converged);
    assert_eq!(report.iterations, 1);
}
