//! Brick split/merge: lossless round trips, conservative coarse–fine faces and
//! a moving front that refines, merges and stays conservative.

use physis_space::Key;
use physis_space::refine::front::{FrontConfig, l1_error, linf_error, refined, uniform};
use physis_space::refine::{BRICK_SIDE, Patch};

/// Mildly varying field so neighbouring cells and bricks differ.
fn field(x: f64, y: f64) -> f64 {
    1.0 + (0.3 * x).sin() * (0.4 * y).cos() + 0.05 * x
}

/// A front in `x` under a broad band in `y`: the classic case where adaptive
/// resolution should beat a flat grid of the same layout.
fn front(x: f64, y: f64) -> f64 {
    let ramp = 0.5 * (1.0 + ((x - 16.0) / 1.2).tanh());
    let band = (-((y - 8.0) / 3.0).powi(2)).exp();
    ramp * band
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max)
}

#[test]
fn split_injects_the_parent_and_merge_is_lossless() {
    let mut patch = Patch::uniform(2, 0, [2, 1], field).unwrap();
    let parent_key = Key::new(0, [1, 0]);
    let before = patch.layout();
    let mass_before = patch.mass();
    let original = patch.brick(parent_key).unwrap().values().to_vec();

    let children = patch.split(parent_key).unwrap();
    assert!(patch.brick(parent_key).is_none());
    for (index, child) in children.iter().enumerate() {
        let brick = patch.brick(*child).expect("child exists");
        assert_eq!(brick.level(), 1);
        let qx = index % 2;
        let qy = index / 2;
        for lj in 0..BRICK_SIDE {
            for li in 0..BRICK_SIDE {
                let pi = qx * 4 + li / 2;
                let pj = qy * 4 + lj / 2;
                assert_eq!(
                    brick.value(li, lj),
                    original[pj * BRICK_SIDE + pi],
                    "child cell is not the injected parent cell"
                );
            }
        }
    }
    assert_eq!(patch.mass(), mass_before, "split changed total mass");
    assert_eq!(patch.retained(parent_key).unwrap(), original.as_slice());
    // The injected children reproduce the parent field under restriction.
    for (gx, gy) in [(9i64, 2i64), (12, 5), (15, 7)] {
        let average = patch.average_cell(0, gx, gy).unwrap();
        let parent_value = original[gy as usize * BRICK_SIDE + (gx - 8) as usize];
        assert_eq!(average, parent_value, "injection is not piecewise constant");
    }

    let outcome = patch.merge(parent_key).unwrap();
    assert_eq!(outcome.refluxed_mass, 0.0);
    assert!(patch.retained(parent_key).is_none(), "parent kept retained");
    let after = patch.brick(parent_key).unwrap().values();
    let diff = max_diff(&original, after);
    assert_eq!(diff, 0.0, "round trip is not bitwise lossless: {diff:e}");
    assert_eq!(patch.mass(), mass_before);
    assert_eq!(patch.layout(), before);
}

#[test]
fn split_merge_round_trip_stays_lossless_through_two_levels() {
    let mut patch = Patch::uniform(2, 0, [3, 1], field).unwrap();
    let before = patch.layout();
    let keys: Vec<Key> = patch.keys().into_iter().collect();
    for key in keys {
        patch.split(key).unwrap();
    }
    let level_one: Vec<Key> = patch.keys().into_iter().collect();
    for key in level_one {
        patch.split(key).unwrap();
    }
    assert_eq!(patch.stats().splits, 15);
    for key in patch.keys() {
        if let Some(parent) = Patch::parent_of(key)
            && patch.has_children(parent)
        {
            patch.merge(parent).unwrap();
        }
    }
    for key in patch.keys() {
        if let Some(parent) = Patch::parent_of(key)
            && patch.has_children(parent)
        {
            patch.merge(parent).unwrap();
        }
    }
    assert_eq!(patch.stats().merges, 15);
    assert_eq!(patch.layout(), before);
}

#[test]
fn merge_refluxes_the_children_register_into_the_parent() {
    // Two base bricks side by side. The left stays at level 1; the right refines
    // its left half to level 2, so faces between left and right are level-1
    // coarse vs level-2 fine and accumulate register mass on the left cells.
    let mut patch = Patch::uniform(2, 0, [2, 1], |x, y| 1.0 + 0.5 * x + 0.25 * y).unwrap();
    let left = Key::new(0, [0, 0]);
    patch.split(left).unwrap();
    let right = Key::new(0, [1, 0]);
    patch.split(right).unwrap();
    let deep = Key::new(1, [2, 0]);
    patch.split(deep).unwrap();

    let flow = physis_space::refine::Flow::new([0.5, 0.0]);
    patch.advance(&flow, 0.5);
    let pending = patch.pending_mass();
    assert!(
        pending > 0.0,
        "expected coarse-fine faces to leave register mass in flight"
    );

    let mass_before = patch.mass();
    let pending_before = patch.pending_mass();
    let pending_net_before = patch.pending_net();
    assert!(patch.pending_entries() > 0);
    let outcome = patch.merge(left).unwrap();
    assert!(
        outcome.refluxed_mass.abs() > 0.0,
        "merge did not reflux the level-1 register"
    );
    assert!(outcome.refluxed_mass.abs() <= pending_before + 1e-15);
    // The reflux is mass that was already in flight, so it moves into the
    // parent rather than appearing from nowhere.
    assert!(
        (patch.mass() - mass_before - outcome.refluxed_mass).abs() < 1e-15,
        "merge reflux changed total mass"
    );
    assert!(
        (patch.mass() + patch.pending_net() - mass_before - pending_net_before).abs() < 1e-15,
        "mass plus signed pending register is not conserved across the merge"
    );
    let _ = patch.flush_registers();
    assert!(patch.pending_mass() == 0.0);
    assert_eq!(patch.pending_entries(), 0);
}

#[test]
fn adaptively_split_run_conserves_mass_and_beats_the_flat_grid() {
    let cfg = FrontConfig::default();
    let adaptive = refined(&cfg, front).unwrap();
    let reference = uniform(&cfg, cfg.max_level, front).unwrap();
    let flat = uniform(&cfg, 0, front).unwrap();

    let error_adaptive = l1_error(&reference.patch, &adaptive.patch);
    let error_flat = l1_error(&reference.patch, &flat.patch);
    let linf_adaptive = linf_error(&reference.patch, &adaptive.patch);
    let linf_flat = linf_error(&reference.patch, &flat.patch);

    println!(
        "refined: splits {} merges {} drift {:.3e} error {:.6e} (linf {:.3e}) register {:.3e} in flight {:.3e} residual {:.3e} cells {:?}",
        adaptive.splits,
        adaptive.merges,
        adaptive.mass_drift(),
        error_adaptive,
        linf_adaptive,
        adaptive.register_traffic,
        adaptive.register_in_flight,
        adaptive.register_residual,
        adaptive.cells_per_level
    );
    println!(
        "flat:    drift {:.3e} error {:.6e} (linf {:.3e})",
        flat.mass_drift(),
        error_flat,
        linf_flat
    );
    println!(
        "uniform fine: drift {:.3e} cells {:?}",
        reference.mass_drift(),
        reference.cells_per_level
    );

    assert!(adaptive.splits >= 5, "only {} splits", adaptive.splits);
    assert!(adaptive.merges >= 3, "only {} merges", adaptive.merges);
    assert!(
        adaptive.mass_drift() < 1e-12,
        "refined drift {:.3e}",
        adaptive.mass_drift()
    );
    assert!(
        adaptive.register_residual == 0.0,
        "register residual {:.3e}",
        adaptive.register_residual
    );
    assert!(error_adaptive < error_flat, "refinement did not help");
}

#[test]
fn patch_build_rejects_domain_overflow() {
    assert_eq!(
        Patch::uniform(1, 1, [u32::MAX, 1], |_, _| 0.0).unwrap_err(),
        physis_space::refine::RefineError::DomainOverflow
    );
}

#[test]
#[should_panic(expected = "diffusivity must be finite and non-negative")]
fn advance_with_diffusion_rejects_negative_diffusivity() {
    let mut patch = Patch::uniform(1, 0, [1, 1], |_, _| 1.0).unwrap();
    patch.advance_with_diffusion(&physis_space::refine::Flow::new([0.0, 0.0]), 0.1, -1.0);
}

#[test]
#[should_panic(expected = "time step must be finite")]
fn advance_with_diffusion_rejects_nan_dt() {
    let mut patch = Patch::uniform(1, 0, [1, 1], |_, _| 1.0).unwrap();
    patch.advance_with_diffusion(&physis_space::refine::Flow::new([0.0, 0.0]), f64::NAN, 0.0);
}

#[test]
#[should_panic(expected = "advection velocity must be finite")]
fn advance_with_diffusion_rejects_inf_velocity() {
    let mut patch = Patch::uniform(1, 0, [1, 1], |_, _| 1.0).unwrap();
    patch.advance_with_diffusion(
        &physis_space::refine::Flow::new([f64::INFINITY, 0.0]),
        0.1,
        0.0,
    );
}
