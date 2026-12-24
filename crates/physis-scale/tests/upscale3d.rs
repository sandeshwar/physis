//! 3D effective coefficients: exact laminates, honest bounds and flux closure.

use physis_scale::cell3d::upscale3d;
use physis_scale::field3d::FineField3D;
use physis_scale::tensor3d::{Bounds3, Tensor3, eigenvalues3, isotropic3};

const EXACT: f64 = 1e-10;

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b
}

fn assert_diagonal(tensor: &Tensor3, expected: [f64; 3], label: &str) {
    for (i, row) in tensor.iter().enumerate() {
        assert!(
            rel(row[i], expected[i]) <= EXACT,
            "{label}: K_{i}{i} = {:.12}, expected {:.12}",
            row[i],
            expected[i]
        );
        for (j, &value) in row.iter().enumerate() {
            if i != j {
                assert!(
                    value.abs() <= EXACT,
                    "{label}: off-diagonal K_{i}{j} = {:.3e}",
                    value
                );
            }
        }
    }
}

#[test]
fn layered_x_reproduces_series_and_parallel_means_exactly() {
    // Conductivity varies only along x: the x gradient crosses layers in
    // series (harmonic), while y and z run along them (arithmetic).
    let k = FineField3D::layered_x(&[1.0, 4.0], 4, 4, 4).unwrap();
    let parallel = k.arithmetic_mean();
    let series = k.harmonic_mean();
    assert!((parallel - 2.5).abs() < 1e-15);
    assert!((series - 1.6).abs() < 1e-15);
    let up = upscale3d(&k).unwrap();
    assert_diagonal(&up.tensor, [series, parallel, parallel], "layered_x");
    println!(
        "layered_x (series along x): rel err xx {:.3e}, yy {:.3e}, zz {:.3e}, \
         flux residual {:.3e}, asymmetry {:.3e}",
        rel(up.tensor[0][0], series),
        rel(up.tensor[1][1], parallel),
        rel(up.tensor[2][2], parallel),
        up.flux_residual(),
        up.asymmetry
    );
    assert!(
        up.flux_residual() < EXACT,
        "flux residual {}",
        up.flux_residual()
    );
    assert!(up.asymmetry < EXACT, "asymmetry {}", up.asymmetry);
    assert!(up.bounds(&k).check(&up.tensor, 1e-12).is_ok());
}

#[test]
fn layered_y_reproduces_parallel_and_series_means_exactly() {
    // Layers normal to y: y is the series direction, x and z are parallel.
    // This is the 3D "parallel laminate" orientation.
    let k = FineField3D::layered_y(&[1.0, 4.0], 4, 4, 4).unwrap();
    let parallel = k.arithmetic_mean();
    let series = k.harmonic_mean();
    let up = upscale3d(&k).unwrap();
    assert_diagonal(&up.tensor, [parallel, series, parallel], "layered_y");
    println!(
        "layered_y (parallel to x,z; series along y): rel err xx {:.3e}, yy {:.3e}, zz {:.3e}, \
         flux residual {:.3e}, asymmetry {:.3e}",
        rel(up.tensor[0][0], parallel),
        rel(up.tensor[1][1], series),
        rel(up.tensor[2][2], parallel),
        up.flux_residual(),
        up.asymmetry
    );
    assert!(
        up.flux_residual() < EXACT,
        "flux residual {}",
        up.flux_residual()
    );
    assert!(up.asymmetry < EXACT, "asymmetry {}", up.asymmetry);
}

#[test]
fn layered_z_reproduces_parallel_and_series_means_exactly() {
    // Layers normal to z: z is the series direction, x and y are parallel.
    let k = FineField3D::layered_z(&[1.0, 4.0], 4, 4, 4).unwrap();
    let parallel = k.arithmetic_mean();
    let series = k.harmonic_mean();
    let up = upscale3d(&k).unwrap();
    assert_diagonal(&up.tensor, [parallel, parallel, series], "layered_z");
    println!(
        "layered_z (parallel to x,y; series along z): rel err xx {:.3e}, yy {:.3e}, zz {:.3e}, \
         flux residual {:.3e}, asymmetry {:.3e}",
        rel(up.tensor[0][0], parallel),
        rel(up.tensor[1][1], parallel),
        rel(up.tensor[2][2], series),
        up.flux_residual(),
        up.asymmetry
    );
    assert!(
        up.flux_residual() < EXACT,
        "flux residual {}",
        up.flux_residual()
    );
    assert!(up.asymmetry < EXACT, "asymmetry {}", up.asymmetry);
}

#[test]
fn a_uniform_field_upscales_to_its_own_value() {
    let k = FineField3D::constant(6, 6, 6, 3.5).unwrap();
    let up = upscale3d(&k).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let expected = if i == j { 3.5 } else { 0.0 };
            assert!(
                (up.tensor[i][j] - expected).abs() < 1e-12,
                "K_{i}{j} = {:.3e}",
                up.tensor[i][j]
            );
        }
    }
    assert!(up.asymmetry < 1e-12, "asymmetry {}", up.asymmetry);
}

#[test]
fn lognormal_effective_values_stay_inside_the_bounds() {
    for &(n, corr, sigma, seed) in &[
        (6usize, 2.0f64, 0.5f64, 1u64),
        (8, 2.0, 1.0, 42),
        (8, 3.0, 1.5, 7),
        (10, 1.5, 2.0, 0xDEAD_BEEF),
        (12, 4.0, 1.0, 123_456),
    ] {
        let k = FineField3D::lognormal(n, n, n, corr, sigma, seed).unwrap();
        let bounds = Bounds3::of(&k);
        assert!(bounds.harmonic < bounds.arithmetic);
        let up = upscale3d(&k).unwrap();
        bounds
            .check(&up.tensor, 1e-12)
            .unwrap_or_else(|err| panic!("seed {seed}, sigma {sigma}, corr {corr}: {err}"));
        assert!(
            up.flux_residual() < 1e-10,
            "flux residual {}",
            up.flux_residual()
        );
        assert!(up.asymmetry < 1e-10, "asymmetry {}", up.asymmetry);
        // The effective tensor is symmetric.
        for i in 0..3 {
            for j in 0..3 {
                assert!((up.tensor[i][j] - up.tensor[j][i]).abs() < 1e-12);
            }
        }
        println!(
            "lognormal n={n}, corr={corr}, sigma={sigma}, seed={seed}: \
             eigenvalues [{:.4e}, {:.4e}, {:.4e}] inside [{:.4e}, {:.4e}], asymmetry {:.2e}",
            eigenvalues3(&up.tensor)[0],
            eigenvalues3(&up.tensor)[1],
            eigenvalues3(&up.tensor)[2],
            bounds.harmonic,
            bounds.arithmetic,
            up.asymmetry
        );
    }
}

#[test]
fn the_bound_check_reports_a_bug_and_not_a_medium() {
    let k = FineField3D::lognormal(8, 8, 8, 2.0, 1.0, 7).unwrap();
    let bounds = Bounds3::of(&k);
    let too_large = isotropic3(bounds.arithmetic * 1.01);
    let err = bounds.check(&too_large, 1e-12).unwrap_err();
    let message = err.to_string();
    assert!(message.contains("upscaling bug"), "{message}");
    let too_small = isotropic3(bounds.harmonic * 0.99);
    assert!(bounds.check(&too_small, 1e-12).is_err());
    // An anisotropic tensor is judged on its eigenvalues, not its diagonal.
    let shifted = [
        [bounds.arithmetic * 1.05, 0.4, 0.0],
        [0.4, bounds.harmonic * 0.5, 0.0],
        [0.0, 0.0, bounds.harmonic],
    ];
    assert!(bounds.check(&shifted, 1e-12).is_err());
    let eigenvalues = eigenvalues3(&shifted);
    assert!(eigenvalues[0] < bounds.harmonic || eigenvalues[2] > bounds.arithmetic);
}
