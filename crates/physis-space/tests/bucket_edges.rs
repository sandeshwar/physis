//! Edge cases around the shared CFL bucket rule, the sleep bookkeeping of the
//! 3D schedule, the deviation activity measure, the work counters and the
//! 3D Morton coordinate limits.

use physis_space::key3d::{MAX_COORD, decode3, encode3};
use physis_space::schedule::{
    ScheduleConfig, ScheduleStats, WorkReport, bucket_for_activity, sum_abs_deviation,
};
use physis_space::schedule3d::{Schedule3, sum_abs_deviation as sum_abs_deviation3};
use physis_space::{Cell3, Key3, Space, Space3, Tile, Tile3};

fn quiet_3d_config() -> ScheduleConfig {
    ScheduleConfig {
        dt: 0.1,
        fine_activity: 1e-2,
        sleep_activity: 1e-6,
        sleep_after: 1,
        wake_flux: 0.0,
    }
}

fn fill_2d(space: &mut Space, value: f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    for cell in cells {
        space.set(cell, value);
    }
}

fn fill_3d(space: &mut Space3, value: f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    for cell in cells {
        space.set(cell, value);
    }
}

#[test]
fn bucket_rule_handles_threshold_boundaries_and_invalid_activity() {
    // At or above the threshold stays finest, and each halving moves one
    // bucket coarser until the coarsest bucket clamps the rest.
    assert_eq!(bucket_for_activity(1.0, 1.0, 4), 0);
    assert_eq!(bucket_for_activity(1.0, 1e9, 4), 0);
    assert_eq!(bucket_for_activity(1.0, 0.5, 4), 1);
    assert_eq!(bucket_for_activity(1.0, 0.25, 4), 2);
    assert_eq!(bucket_for_activity(1.0, 0.125, 4), 3);
    assert_eq!(bucket_for_activity(1.0, 1e-12, 4), 3);
    assert_eq!(bucket_for_activity(1.0, 0.0, 4), 3);
    assert_eq!(bucket_for_activity(1.0, -1.0, 4), 3);
    assert_eq!(bucket_for_activity(1.0, f64::NAN, 4), 3, "NaN is quiet");
    assert_eq!(bucket_for_activity(1.0, f64::INFINITY, 4), 0);

    // A step of 2^b is safe only if activity * 2^b <= 1. Check both
    // neighboring floats at every boundary, where a rounded log can err.
    for (boundary, bucket) in [(0.5_f64, 1), (0.25, 2), (0.125, 3)] {
        assert_eq!(bucket_for_activity(1.0, boundary.next_up(), 4), bucket - 1);
        assert_eq!(bucket_for_activity(1.0, boundary.next_down(), 4), bucket);
    }

    // A non-positive fine threshold cannot gate anything: everything is fine.
    assert_eq!(bucket_for_activity(0.0, 0.0, 4), 0);
    assert_eq!(bucket_for_activity(-1.0, 0.0, 4), 0);

    // A two-level schedule can double the step at half the budget or less.
    assert_eq!(bucket_for_activity(1.0, 0.5, 2), 1);
    assert_eq!(bucket_for_activity(1.0, 0.75, 2), 0);
    assert_eq!(bucket_for_activity(1.0, 1.0, 2), 0);
}

#[test]
fn quiet_3d_bricks_are_counted_as_asleep_without_entering_a_bucket() {
    let mut space = Space3::new(1).unwrap();
    let key = space.alloc(0, [0, 0, 0]).unwrap();
    fill_3d(&mut space, 0.0);
    let mut schedule = Schedule3::new(quiet_3d_config());
    assert_eq!(schedule.bucket_levels(), 2);

    let mut quiet = |_: &Key3, _: &Tile3| 0.0f64;
    let first = schedule.plan_interval(&space, &mut quiet);
    assert!(first.is_empty());
    assert_eq!(first.asleep, 1);
    assert_eq!(first.awake_tiles().count(), 0);
    assert_eq!(first.bucket_count(), 2);
    assert!(first.bucket(0).is_empty());
    assert!(first.bucket(7).is_empty(), "out-of-range buckets are empty");
    assert!(schedule.is_asleep(key));
    assert_eq!(schedule.asleep(), vec![key]);
    assert_eq!(schedule.stats().sleeps, 1);

    // An already sleeping brick is reported asleep again but is not a new sleep.
    let second = schedule.plan_interval(&space, &mut quiet);
    assert_eq!(second.asleep, 1);
    assert_eq!(schedule.stats().sleeps, 1);

    // A wake returns the brick to the bucket its activity asks for.
    assert!(schedule.wake(key));
    assert!(!schedule.is_asleep(key));
    let mut busy = |_: &Key3, _: &Tile3| 1.0f64;
    let third = schedule.plan_interval(&space, &mut busy);
    assert_eq!(third.asleep, 0);
    assert_eq!(third.bucket(0), &[key]);
    assert!(third.awake_tiles().any(|awake| *awake == key));
    assert!(schedule.asleep().is_empty());
}

#[test]
fn deviation_activity_ignores_a_uniform_offset_and_measures_the_widest_departure() {
    // A uniform 2D brick has no motion: the measure cannot keep it awake
    // just because its constant value is large.
    let mut space = Space::new(1).unwrap();
    let key = space.alloc(0, [0, 0]).unwrap();
    fill_2d(&mut space, 2.5);
    let tile: &Tile = space.tile(key).unwrap();
    assert_eq!(sum_abs_deviation(tile), 0.0);

    // One cell lifted by 2.0 puts the mean at 2.5 + 2/64; the spike departs
    // from it by 2 - 2/64 and every other cell by 2/64.
    space.set(physis_space::Cell::new(0, 0), 4.5);
    let tile = space.tile(key).unwrap();
    let cells = tile.values().len() as f64;
    let expected = 2.0 - 2.0 / cells;
    assert!(
        (sum_abs_deviation(tile) - expected).abs() < 1e-12,
        "{} vs {expected}",
        sum_abs_deviation(tile)
    );
    // Shifting every value leaves the deviation unchanged.
    fill_2d(&mut space, 2.5);
    space.set(physis_space::Cell::new(0, 0), 4.5);
    let shifted = space.tile(key).unwrap();
    let before = sum_abs_deviation(shifted);
    fill_2d(&mut space, 12.5);
    space.set(physis_space::Cell::new(0, 0), 14.5);
    let after = sum_abs_deviation(space.tile(key).unwrap());
    assert!((before - after).abs() < 1e-12);

    // Same contract on a 3D brick (512 cells).
    let mut space3 = Space3::new(1).unwrap();
    let key3 = space3.alloc(0, [0, 0, 0]).unwrap();
    fill_3d(&mut space3, 1.0);
    let tile3: &Tile3 = space3.tile(key3).unwrap();
    assert_eq!(sum_abs_deviation3(tile3), 0.0);
    space3.set(Cell3::new(0, 0, 0), 2.0);
    let tile3 = space3.tile(key3).unwrap();
    let cells3 = tile3.values().len() as f64;
    let expected3 = 1.0 - 1.0 / cells3;
    assert!((sum_abs_deviation3(tile3) - expected3).abs() < 1e-12);
}

#[test]
fn work_report_handles_zero_and_saturating_counters() {
    // Before the first interval the bucket count falls back to the two-level
    // default and no work has been measured.
    let empty = ScheduleStats::default();
    assert_eq!(empty.bucket_levels(), 2);
    assert_eq!(empty.finest_equivalent_steps(), 0);
    assert_eq!(empty.total_tile_steps(), 0);
    assert_eq!(empty.active_buckets(), 0);
    assert_eq!(empty.tiles_per_bucket().len(), 2);
    let report = empty.work();
    assert_eq!(report.actual_tile_steps, 0);
    assert_eq!(report.saved_tile_steps(), 0);
    assert_eq!(report.saved_fraction(), 0.0, "0/0 must not be NaN");
    assert_eq!(report.active_buckets(), 0);
    assert_eq!(report.tiles_per_bucket().len(), 2);

    // Bucket b steps are worth 2^b finest steps.
    let stats = ScheduleStats {
        intervals: 3,
        bucket_levels: 3,
        bucket_tile_steps: [2, 3, 1, 0],
        all_finest_tile_steps: 24,
        ..ScheduleStats::default()
    };
    assert_eq!(stats.finest_equivalent_steps(), 2 + 6 + 4);
    assert_eq!(stats.total_tile_steps(), 6);
    assert_eq!(stats.active_buckets(), 3);
    assert_eq!(stats.tiles_per_bucket().len(), 3);
    let work = stats.work();
    assert_eq!(work.actual_tile_steps, 6);
    assert_eq!(work.saved_tile_steps(), 18);
    assert_eq!(work.saved_fraction(), 0.75);
    assert_eq!(work.active_buckets(), 3);
    assert_eq!(work.tiles_per_bucket().len(), 3);

    // More measured work than the counterfactual saturates instead of
    // wrapping and never reports a negative saving.
    let overrun = WorkReport {
        bucket_levels: 2,
        bucket_tiles: [5, 0, 0, 0],
        bucket_steps: [10, 0, 0, 0],
        actual_tile_steps: 10,
        all_finest_tile_steps: 4,
    };
    assert_eq!(overrun.saved_tile_steps(), 0);
    assert_eq!(overrun.saved_fraction(), 0.0);
}

#[test]
fn morton_3d_keys_use_all_63_bits_and_mask_coordinates() {
    // The low bit of each axis lands at stride three.
    assert_eq!(encode3([1, 0, 0]), 1);
    assert_eq!(encode3([0, 1, 0]), 2);
    assert_eq!(encode3([0, 0, 1]), 4);
    assert_eq!(encode3([1, 1, 1]), 7);
    assert_eq!(encode3([2, 0, 0]), 1 << 3);
    assert_eq!(encode3([0, 2, 0]), 1 << 4);
    assert_eq!(encode3([0, 0, 2]), 1 << 5);

    // Coordinates above the 21-bit limit are ignored, not wrapped.
    assert_eq!(encode3([MAX_COORD + 1, 0, 0]), 0);
    assert_eq!(encode3([0, MAX_COORD + 1, 0]), 0);
    assert_eq!(encode3([0, 0, MAX_COORD + 1]), 0);

    // The largest representable triple fills every bit of the 63-bit word.
    assert_eq!(encode3([MAX_COORD; 3]), (1u64 << 63) - 1);
    assert_eq!(decode3((1u64 << 63) - 1), [MAX_COORD; 3]);
    assert_eq!(decode3(encode3([MAX_COORD, 1234, 0])), [MAX_COORD, 1234, 0]);

    let key = Key3::new(2, [MAX_COORD, 3, 7]);
    assert_eq!(key.level(), 2);
    assert_eq!(key.tile(), [MAX_COORD, 3, 7]);
    assert_eq!(key.morton(), encode3([MAX_COORD, 3, 7]));

    assert_eq!(Cell3::new(1, 2, 3).offset(-1, 5, 8), Cell3::new(0, 7, 11));
}
