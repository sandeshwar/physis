//! Effective coefficients from local structure, and the honest bounds.

use physis_scale::cell::upscale;
use physis_scale::field::FineField;
use physis_scale::tensor::{Bounds, eigenvalues};

const EXACT: f64 = 1e-10;

#[test]
fn parallel_layers_reproduce_the_arithmetic_mean_exactly() {
    // Conductivity varies only along y, so an x-directed gradient runs along
    // the layers: the effective value is the parallel (arithmetic) mean, and
    // across the layers it is the series (harmonic) mean.
    let k = FineField::layered_y(&[1.0, 4.0], 4, 8).unwrap();
    let up = upscale(&k).unwrap();
    let parallel = k.arithmetic_mean();
    let series = k.harmonic_mean();
    assert_eq!(parallel, 2.5);
    assert_eq!(series, 1.6);
    let rel = |a: f64, b: f64| (a - b).abs() / b;
    assert!(
        rel(up.tensor[0][0], parallel) <= EXACT,
        "parallel layers must give the arithmetic mean exactly, got {} vs {}",
        up.tensor[0][0],
        parallel
    );
    assert!(
        rel(up.tensor[1][1], series) <= EXACT,
        "across parallel layers the series mean must hold, got {} vs {}",
        up.tensor[1][1],
        series
    );
    assert!(up.tensor[0][1].abs() < EXACT && up.tensor[1][0].abs() < EXACT);
    assert!(up.flux_residual() < EXACT);
    println!(
        "parallel laminate Kyy vs harmonic mean: {:.3e}",
        rel(up.tensor[1][1], series)
    );
}

#[test]
fn series_layers_reproduce_the_harmonic_mean_exactly() {
    // Conductivity varies only along x: the x-directed gradient crosses the
    // layers in series. The two-point flux with harmonic faces is exact here,
    // so this is an identity rather than an approximation.
    let k = FineField::layered_x(&[1.0, 4.0], 4, 8).unwrap();
    let up = upscale(&k).unwrap();
    let rel = |a: f64, b: f64| (a - b).abs() / b;
    assert!(
        rel(up.tensor[0][0], k.harmonic_mean()) <= EXACT,
        "series layers must give the harmonic mean exactly, got {} vs {}",
        up.tensor[0][0],
        k.harmonic_mean()
    );
    assert!(
        rel(up.tensor[1][1], k.arithmetic_mean()) <= EXACT,
        "along series layers the parallel mean must hold, got {} vs {}",
        up.tensor[1][1],
        k.arithmetic_mean()
    );
    println!(
        "series laminate Kxx vs harmonic mean: {:.3e}",
        rel(up.tensor[0][0], k.harmonic_mean())
    );
}

#[test]
fn a_uniform_field_upscales_to_its_own_value() {
    let k = FineField::constant(8, 8, 3.5).unwrap();
    let up = upscale(&k).unwrap();
    assert!((up.tensor[0][0] - 3.5).abs() < 1e-12);
    assert!((up.tensor[1][1] - 3.5).abs() < 1e-12);
    assert!(up.tensor[0][1].abs() < 1e-15);
    assert!(up.asymmetry < 1e-12, "asymmetry {}", up.asymmetry);
}

#[test]
fn lognormal_effective_values_stay_inside_the_bounds() {
    let mut worst_flux = 0.0_f64;
    for &(nx, corr, sigma, seed) in &[
        (16usize, 4.0f64, 0.5f64, 1u64),
        (16, 2.0, 1.0, 42),
        (32, 4.0, 1.5, 7),
        (32, 1.0, 2.0, 0xDEAD_BEEF),
        (64, 8.0, 1.0, 123_456),
    ] {
        let k = FineField::lognormal(nx, nx, corr, sigma, seed).unwrap();
        let bounds = Bounds::of(&k);
        assert!(bounds.harmonic < bounds.arithmetic);
        let up = upscale(&k).unwrap();
        bounds
            .check(&up.tensor, 1e-12)
            .unwrap_or_else(|err| panic!("seed {seed}, sigma {sigma}, corr {corr}: {err}"));
        // The measured fine flux and the fitted tensor agree: the tensor is
        // not a decorative number, it is the flux the block actually carries.
        assert!(
            up.flux_residual() < 1e-10,
            "flux residual {}",
            up.flux_residual()
        );
        worst_flux = worst_flux.max(up.flux_residual());
        assert!(up.asymmetry < 1e-10, "asymmetry {}", up.asymmetry);
    }
    println!("upscaled tensor worst flux residual: {worst_flux:.3e}");
}

#[test]
fn the_bound_check_reports_a_bug_and_not_a_medium() {
    // A method that returns outside the bounds is a bug. The check has to fail
    // loudly and say so, which is the point of keeping the bounds around.
    let k = FineField::lognormal(16, 16, 4.0, 1.0, 7).unwrap();
    let bounds = Bounds::of(&k);
    let too_large = physis_scale::tensor::isotropic(bounds.arithmetic * 1.01);
    let err = bounds.check(&too_large, 1e-12).unwrap_err();
    let message = err.to_string();
    assert!(message.contains("upscaling bug"), "{message}");
    assert!(message.contains(&format!("{:.6e}", bounds.arithmetic)));
    let too_small = physis_scale::tensor::isotropic(bounds.harmonic * 0.99);
    assert!(bounds.check(&too_small, 1e-12).is_err());
    // An anisotropic tensor is judged on its eigenvalues, not on its diagonal.
    let shifted = [
        [bounds.arithmetic * 1.05, 0.4],
        [0.4, bounds.harmonic * 0.5],
    ];
    assert!(bounds.check(&shifted, 1e-12).is_err());
    let [low, high] = eigenvalues(&shifted);
    assert!(low < bounds.harmonic || high > bounds.arithmetic);
}

#[test]
fn non_power_of_two_laminates_remain_exact() {
    let rel = |a: f64, b: f64| (a - b).abs() / b;
    for &(layers, repeats, other) in &[(3usize, 2usize, 10usize), (3, 1, 6)] {
        let kx = FineField::layered_x(&[1.0, 4.0, 10.0][..layers], repeats, other).unwrap();
        let up_x = upscale(&kx).unwrap();
        assert!(rel(up_x.tensor[0][0], kx.harmonic_mean()) <= EXACT);
        assert!(rel(up_x.tensor[1][1], kx.arithmetic_mean()) <= EXACT);
        assert!(up_x.asymmetry < EXACT);
        assert!(up_x.flux_residual() < EXACT);

        let ky = FineField::layered_y(&[1.0, 4.0, 10.0][..layers], repeats, other).unwrap();
        let up_y = upscale(&ky).unwrap();
        assert!(rel(up_y.tensor[0][0], ky.arithmetic_mean()) <= EXACT);
        assert!(rel(up_y.tensor[1][1], ky.harmonic_mean()) <= EXACT);
        assert!(up_y.asymmetry < EXACT);
        assert!(up_y.flux_residual() < EXACT);
    }
}
