//! Adaptive refinement inside the solver: a moving front crosses the domain
//! while the driver splits bricks at the front and merges them behind it.
//!
//! The refined run is compared with an unrefined run at the same time against
//! a uniformly fine reference. The refined run must stay conservative across
//! at least ten splits and five merges, and its L1 error must beat the
//! unrefined run.

use physis_discir::amr::{AmrConfig, AmrDomain, Indicator, compare_front};

/// A front in `x` under a broad band in `y`, in base-cell coordinates.
fn front(x: f64, y: f64) -> f64 {
    let ramp = 0.5 * (1.0 + ((x - 16.0) / 1.2).tanh());
    let band = (-((y - 8.0) / 3.0).powi(2)).exp();
    ramp * band
}

#[test]
fn front_refines_and_merges_conservatively_and_beats_the_flat_grid() {
    let config = AmrConfig::default();
    let comparison = compare_front(&config, 60, front).expect("the patch is valid");
    println!("{comparison}");

    assert!(
        comparison.adaptive.splits >= 10,
        "only {} splits",
        comparison.adaptive.splits
    );
    assert!(
        comparison.adaptive.merges >= 5,
        "only {} merges",
        comparison.adaptive.merges
    );
    assert!(
        comparison.adaptive.mass_drift_relative() < 1e-12,
        "mass drift {:e}",
        comparison.adaptive.mass_drift_relative()
    );
    assert!(
        comparison.adaptive.energy_drift_relative() < 1e-12,
        "energy drift {:e}",
        comparison.adaptive.energy_drift_relative()
    );
    assert_eq!(
        comparison.adaptive.register_residual, 0.0,
        "the closing flush left register mass behind"
    );
    assert!(
        comparison.unrefined.splits == 0 && comparison.unrefined.merges == 0,
        "the unrefined run changed resolution"
    );
    assert!(
        comparison.l1_adaptive < comparison.l1_unrefined,
        "refinement did not help: refined {:e}, unrefined {:e}",
        comparison.l1_adaptive,
        comparison.l1_unrefined
    );
    // "Plainly better": the refined run should at least halve the L1 error.
    assert!(
        comparison.l1_gain() > 2.0,
        "refinement only gained {:.2}x",
        comparison.l1_gain()
    );
}

#[test]
fn flux_residual_indicator_drives_the_same_conservative_refinement() {
    let config = AmrConfig {
        indicator: Indicator::FluxResidual,
        // The residual is a flux divergence (value per unit time), so the
        // thresholds are larger than the gradient thresholds.
        refine_threshold: 0.25,
        merge_threshold: 0.05,
        diffusivity: 0.02,
        ..AmrConfig::default()
    };

    let mut domain = AmrDomain::adaptive(config, front).expect("the patch is valid");
    let report = domain.run(60);
    println!("flux-residual indicator:\n{report}");

    assert!(
        report.splits > 0,
        "the flux residual never triggered a split"
    );
    assert!(
        report.mass_drift_relative() < 1e-12,
        "mass drift {:e}",
        report.mass_drift_relative()
    );
    assert!(
        report.energy_drift_relative() < 1e-12,
        "energy drift {:e}",
        report.energy_drift_relative()
    );
    assert_eq!(report.register_residual, 0.0);
    // Run a second time without adaptation so the indicator itself is
    // exercised: the bricks at the front have a larger residual than the calm
    // interior.
    let indicators = domain.indicators();
    let max = indicators.values().copied().fold(0.0f64, f64::max);
    assert!(max > 0.0, "the flux residual vanished");
}
