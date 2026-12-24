//! 3D adaptive refinement front demo: a moving front crosses the domain while
//! the AMR driver splits bricks at the front and merges them behind it, and
//! the tiled solver sleeps the bricks the front has not reached.

use physis_discir::amr3d::{AmrConfig3D, AmrDomain3D, Indicator, Patch3D, compare_front3d};
use physis_discir::tiled3d::TiledDomain3D;
use physis_discir::*;

/// A front in `x` under a broad band in `y` and `z`, in base-cell coordinates.
fn front(x: f64, y: f64, z: f64) -> f64 {
    let ramp = 0.5 * (1.0 + ((x - 16.0) / 1.2).tanh());
    let band = (-((y - 8.0) / 3.0).powi(2) - ((z - 4.0) / 1.5).powi(2)).exp();
    ramp * band
}

#[test]
fn front_refines_and_merges_conservatively_and_beats_the_flat_grid() {
    let config = AmrConfig3D {
        bricks: [8, 2, 1],
        ..AmrConfig3D::default()
    };
    let comparison = compare_front3d(&config, 50, front).expect("the patch is valid");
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
}

#[test]
fn flux_residual_indicator_drives_the_same_conservative_refinement() {
    let config = AmrConfig3D {
        bricks: [8, 2, 1],
        indicator: Indicator::FluxResidual,
        // The residual is a flux divergence (value per unit time), so the
        // thresholds are larger than the gradient thresholds.
        refine_threshold: 0.25,
        merge_threshold: 0.05,
        diffusivity: 0.02,
        ..AmrConfig3D::default()
    };

    let mut domain = AmrDomain3D::adaptive(config, front).expect("the patch is valid");
    let report = domain.run(50);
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
    let indicators = domain.indicators();
    let max = indicators.values().copied().fold(0.0f64, f64::max);
    assert!(max > 0.0, "the flux residual vanished");
}

#[test]
fn mass_plus_register_is_invariant_across_every_interval() {
    let config = AmrConfig3D {
        bricks: [8, 2, 1],
        ..AmrConfig3D::default()
    };
    let mut domain = AmrDomain3D::adaptive(config, front).unwrap();
    let initial = domain.mass();
    for interval in 0..20 {
        domain.adapt();
        domain.advance();
        let total = domain.patch().mass() + domain.patch().pending_net();
        assert!(
            (total - initial).abs() / initial < 1e-12,
            "interval {interval}: mass + register moved from {initial:e} to {total:e}"
        );
    }
}

#[test]
fn split_and_merge_round_trip_is_lossless() {
    let mut patch = Patch3D::uniform(1, 0, [1, 1, 1], |x, y, z| {
        1.0 + 0.125 * x + 0.25 * y - 0.375 * z
    })
    .unwrap();
    let key = physis_space::Key3::new(0, [0, 0, 0]);
    let mass = patch.mass();
    let parent = patch.brick(key).unwrap().values().to_vec();
    patch.split(key).unwrap();
    assert!(patch.brick(key).is_none());
    patch.merge(key).unwrap();
    assert_eq!(patch.brick(key).unwrap().values(), parent.as_slice());
    assert_eq!(patch.mass(), mass);
}

#[test]
fn tiled_front_sleeps_quiet_bricks_and_conserves_mass() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 32, 8, 8).unwrap();
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, y, z| {
        if x < 0.25 && (y - 0.5).abs() < 0.25 && (z - 0.5).abs() < 0.25 {
            1.0
        } else {
            0.0
        }
    });
    field.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::uniform(&grid, [0.5, 0.0, 0.0], 0.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic());
    let mut domain = TiledDomain3D::from_field(&field, [4, 1, 1], model.clone()).unwrap();
    let dt = 0.8 * CflControl3D::new(0.5).stable_dt(&model).unwrap();
    let config = domain.schedule_mut().config_mut();
    config.dt = dt;
    config.fine_activity = 1e-3;
    config.sleep_activity = 1e-6;
    config.sleep_after = 3;
    config.wake_flux = 0.0;

    let quiet = domain.run(6);
    let arrival = domain.run(25);
    println!("{quiet}\n{arrival}");

    assert_eq!(quiet.bricks, 4);
    assert!(
        quiet.steps.skipped_brick_steps > 0,
        "no brick fell asleep behind the front"
    );
    let levels = quiet.level_distribution();
    assert!((levels.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(
        levels[2] > 0.0,
        "the level distribution has no asleep share"
    );
    assert!(arrival.wakes >= 1, "the front should wake a sleeping brick");
    let total = quiet.scalar_start;
    let drift = (arrival.scalar_end - total).abs() / total;
    assert!(drift < 1e-12, "the conserved total moved by {drift:e}");
}
