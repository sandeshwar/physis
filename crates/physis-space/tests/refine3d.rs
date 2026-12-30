//! 3D brick split/merge: lossless round trips, conservative coarse–fine faces
//! and a moving front that refines, merges and stays conservative.

use physis_space::Key3;
use physis_space::refine3d::front::{FrontConfig3, l1_error, linf_error, refined, uniform};
use physis_space::refine3d::{BRICK_SIDE, Flow3, Patch3};

fn cell_index(lx: usize, ly: usize, lz: usize) -> usize {
    (lz * BRICK_SIDE + ly) * BRICK_SIDE + lx
}

/// Mildly varying field so neighbouring cells and bricks differ.
fn field(x: f64, y: f64, z: f64) -> f64 {
    1.0 + (0.3 * x).sin() * (0.4 * y).cos() + 0.05 * x + 0.03 * z
}

/// A slab front in `x` under a broad band in `y` and `z`: the classic case
/// where adaptive resolution should beat a flat grid of the same layout.
fn front(x: f64, y: f64, z: f64) -> f64 {
    let ramp = 0.5 * (1.0 + ((x - 3.5) / 1.2).tanh());
    let radius = (y - 4.0).powi(2) + (z - 4.0).powi(2);
    let band = (-radius / (2.0 * 2.5 * 2.5)).exp();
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
    let mut patch = Patch3::uniform(2, 0, [2, 1, 1], field).unwrap();
    let parent_key = Key3::new(0, [1, 0, 0]);
    let before = patch.layout();
    let mass_before = patch.mass();
    let original = patch.brick(parent_key).unwrap().values().to_vec();

    let children = patch.split(parent_key).unwrap();
    assert!(patch.brick(parent_key).is_none());
    for (slot, child) in children.iter().enumerate() {
        let brick = patch.brick(*child).expect("child exists");
        assert_eq!(brick.level(), 1);
        let qx = slot % 2;
        let qy = (slot / 2) % 2;
        let qz = slot / 4;
        for lk in 0..BRICK_SIDE {
            for lj in 0..BRICK_SIDE {
                for li in 0..BRICK_SIDE {
                    let pi = qx * 4 + li / 2;
                    let pj = qy * 4 + lj / 2;
                    let pk = qz * 4 + lk / 2;
                    assert_eq!(
                        brick.value(li, lj, lk),
                        original[cell_index(pi, pj, pk)],
                        "child cell is not the injected parent cell"
                    );
                }
            }
        }
    }
    assert!(
        (patch.mass() - mass_before).abs() <= 1e-12 * mass_before.abs().max(1.0),
        "split changed total mass"
    );
    assert_eq!(patch.retained(parent_key).unwrap(), original.as_slice());
    // The injected children reproduce the parent field under restriction.
    for (gx, gy, gz) in [(9i64, 2i64, 3i64), (12, 5, 6), (15, 7, 7)] {
        let average = patch.average_cell(0, gx, gy, gz).unwrap();
        let lx = (gx - 8) as usize;
        let ly = gy as usize;
        let lz = gz as usize;
        let parent_value = original[cell_index(lx, ly, lz)];
        assert!(
            (average - parent_value).abs() < 1e-12,
            "injection is not piecewise constant"
        );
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
    let mut patch = Patch3::uniform(2, 0, [2, 1, 1], field).unwrap();
    let before = patch.layout();
    let keys: Vec<Key3> = patch.keys().into_iter().collect();
    for key in keys {
        patch.split(key).unwrap();
    }
    let level_one: Vec<Key3> = patch.keys().into_iter().collect();
    for key in level_one {
        patch.split(key).unwrap();
    }
    assert_eq!(patch.stats().splits, 18);
    for key in patch.keys() {
        if let Some(parent) = Patch3::parent_of(key)
            && patch.has_children(parent)
        {
            patch.merge(parent).unwrap();
        }
    }
    for key in patch.keys() {
        if let Some(parent) = Patch3::parent_of(key)
            && patch.has_children(parent)
        {
            patch.merge(parent).unwrap();
        }
    }
    assert_eq!(patch.stats().merges, 18);
    assert_eq!(patch.layout(), before);
}

#[test]
fn merge_refluxes_the_children_register_into_the_parent() {
    let mut patch = Patch3::uniform(2, 0, [2, 1, 1], |x, y, z| {
        1.0 + 0.5 * x + 0.25 * y + 0.125 * z
    })
    .unwrap();
    let left = Key3::new(0, [0, 0, 0]);
    patch.split(left).unwrap();
    let right = Key3::new(0, [1, 0, 0]);
    patch.split(right).unwrap();
    let deep = Key3::new(1, [2, 0, 0]);
    patch.split(deep).unwrap();

    let flow = Flow3::new([0.5, 0.0, 0.0]);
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
    let cfg = FrontConfig3::default();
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

    assert!(adaptive.splits >= 10, "only {} splits", adaptive.splits);
    assert!(adaptive.merges >= 5, "only {} merges", adaptive.merges);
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
fn coordinates_above_max_coord_are_rejected_without_aliasing() {
    use physis_space::key3d::MAX_COORD;
    use physis_space::refine3d::RefineError3;
    use physis_space::{Cell3, Space3, SpaceError3};

    let mut space = Space3::new(1).unwrap();
    space.alloc(0, [0, 0, 0]).unwrap();
    let wrap = MAX_COORD + 1;
    assert_eq!(
        space.alloc(0, [wrap, 0, 0]),
        Err(SpaceError3::TileOutOfRange { tile: [wrap, 0, 0] })
    );
    assert_eq!(
        space.key_of(0, Cell3::new(i64::from(wrap) * 8, 0, 0)),
        Err(SpaceError3::CellOutOfRange {
            cell: Cell3::new(i64::from(wrap) * 8, 0, 0)
        })
    );
    assert_eq!(space.get(Cell3::new(i64::from(wrap) * 8, 0, 0)), None);

    assert_eq!(
        Patch3::uniform(1, 1, [u32::MAX, 1, 1], |_, _, _| 0.0).unwrap_err(),
        RefineError3::DomainOverflow
    );
    assert_eq!(
        Patch3::new(0, [MAX_COORD + 2, 1, 1]).unwrap_err(),
        RefineError3::TileOutOfRange {
            tile: [MAX_COORD + 1, 0, 0]
        }
    );
    let patch = Patch3::new(1, [1, 1, 1]).unwrap();
    assert_eq!(patch.children_of(Key3::new(0, [MAX_COORD, 0, 0])), None);
    assert_eq!(
        patch.cell_value(0, i64::from(MAX_COORD + 1) * 8, 0, 0),
        None
    );
}

#[test]
fn fine_substeps_sample_the_coarse_cell_before_its_update() {
    let mut patch = Patch3::uniform(2, 0, [2, 1, 1], |_, _, _| 1.0).unwrap();
    patch.split(Key3::new(0, [1, 0, 0])).unwrap();
    patch.split(Key3::new(1, [2, 0, 0])).unwrap();
    let mass = patch.mass();
    patch.advance(&Flow3::new([1., 0., 0.]), 1.);
    patch.flush_registers();
    assert_eq!(patch.mass(), mass);
    // In a closed box only the two outer walls should change.
    for x in 1..15 {
        assert_eq!(patch.average_cell(0, x, 1, 1), Some(1.0), "x = {x}");
    }
}

#[test]
fn oversized_3d_advection_step_is_subdivided() {
    let mut patch = Patch3::uniform(0, 0, [1; 3], |x, _, _| f64::from(x.floor() == 2.)).unwrap();
    let mass = patch.mass();
    patch.advance(&Flow3::new([1., 0., 0.]), 2.);
    assert_eq!(patch.mass(), mass);
    for x in 0..8 {
        assert_eq!(patch.cell_value(0, x, 1, 1), Some(f64::from(x == 4)));
    }
}
