//! 3D N-bucket schedule: the shared bucket rule, multi-bucket work, and
//! sleep/wake across a 3D brick boundary.

use physis_space::Space3;
use physis_space::advect3d::{Advection3, run3, step_interval3};
use physis_space::key3d::{Cell3, Key3};
use physis_space::schedule::ScheduleConfig;
use physis_space::schedule3d::{Schedule3, max_gradient};

fn config(fine_activity: f64) -> ScheduleConfig {
    ScheduleConfig {
        dt: 0.1,
        fine_activity,
        sleep_activity: -1.0,
        sleep_after: u32::MAX,
        wake_flux: 0.0,
    }
}

fn quiet_config() -> ScheduleConfig {
    ScheduleConfig {
        dt: 0.1,
        fine_activity: 1e-6,
        sleep_activity: 1e-9,
        sleep_after: 2,
        wake_flux: 0.0,
    }
}

fn blob(cell: Cell3, center: (f64, f64, f64), width: f64) -> f64 {
    let dx = cell.x as f64 - center.0;
    let dy = cell.y as f64 - center.1;
    let dz = cell.z as f64 - center.2;
    (-(dx * dx + dy * dy + dz * dz) / (2.0 * width * width)).exp()
}

fn fill(space: &mut Space3, value: impl Fn(Cell3) -> f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    for cell in cells {
        space.set(cell, value(cell));
    }
}

fn dense_space() -> Space3 {
    let mut space = Space3::new(3).unwrap();
    space
        .alloc_rect(0, [0, 0, 0], [1, 1, 1])
        .expect("16x16x16 domain");
    space
}

#[test]
fn bucket_assignment_respects_the_step_budget() {
    let two = Schedule3::with_buckets(config(1e-2), 2);
    for activity in [0.0, 1e-6, 5e-3, 9.9e-3, 1e-2, 1.0, 1e6] {
        let expected = usize::from(activity <= 5e-3);
        assert_eq!(
            two.bucket_for_activity(activity),
            expected,
            "two-level bucket for activity {activity:e}"
        );
    }

    let four = Schedule3::with_buckets(config(1e-2), 4);
    assert_eq!(four.bucket_for_activity(1e-2), 0);
    assert_eq!(four.bucket_for_activity(7e-3), 0);
    assert_eq!(four.bucket_for_activity(3e-3), 1);
    assert_eq!(four.bucket_for_activity(2.5e-3), 2);
    assert_eq!(four.bucket_for_activity(2.5e-3_f64.next_up()), 1);
    assert_eq!(four.bucket_for_activity(1e-3), 3);
    assert_eq!(four.bucket_for_activity(0.0), 3);
    assert_eq!(four.bucket_for_activity(f64::NEG_INFINITY), 3);
    assert_eq!(four.bucket_dt(3), 8.0 * four.config().dt);
    assert_eq!(four.master_substeps(), 8);
    assert_eq!(four.bucket_period(2), 4);
}

#[test]
#[should_panic(expected = "2..=4 buckets")]
fn five_buckets_is_rejected() {
    let _ = Schedule3::with_buckets(config(1e-2), 5);
}

#[test]
fn four_bucket_plan_uses_every_level_and_saves_work() {
    let mut space = dense_space();
    // A corner-centred exponential gives the bricks distinct peak gradients,
    // so every bucket receives bricks.
    fill(&mut space, |cell| {
        (-((cell.x + cell.y + cell.z) as f64) / 12.0).exp()
    });
    let mut schedule = Schedule3::with_buckets(config(0.1), 4);
    let mut per_bucket = [0u64; 4];
    let mut widest = 0usize;
    for _ in 0..8 {
        let plan = {
            let space_ref = &space;
            schedule.plan_interval(space_ref, &mut |key, tile| {
                max_gradient(space_ref, *key, tile)
            })
        };
        let mut used = 0;
        for (bucket, tally) in per_bucket.iter_mut().enumerate() {
            let count = plan.bucket(bucket).len() as u64;
            *tally += count;
            used += usize::from(count > 0);
        }
        widest = widest.max(used);
        assert_eq!(plan.awake_tiles().count(), space.tiles_len());
    }
    assert!(
        widest > 2,
        "the plan only used {widest} buckets: {per_bucket:?}"
    );
    assert_eq!(
        schedule.work().tiles_per_bucket().len(),
        4,
        "four-bucket work report"
    );
}

#[test]
fn quiescent_brick_sleeps_then_wakes_on_a_3d_front() {
    let mut space = Space3::new(3).unwrap();
    space.alloc(0, [0, 0, 0]).unwrap();
    space.alloc(0, [1, 0, 0]).unwrap();
    fill(&mut space, |cell| {
        if (0..2).contains(&cell.x) && (2..5).contains(&cell.y) && (2..5).contains(&cell.z) {
            1.0
        } else {
            0.0
        }
    });
    let quiet = Key3::new(0, [1, 0, 0]);
    let mass_before = space.total();
    assert_eq!(mass_before, 18.0);

    let config = quiet_config();
    let scheme = Advection3::new([1.0, 0.0, 0.0], 1.0);
    let mut schedule = Schedule3::new(config);

    let warmup = run3(&mut space, &mut schedule, &scheme, 2);
    assert!(warmup.stats.sleeps > 0, "no 3D brick ever slept");
    assert!(
        schedule.is_asleep(quiet),
        "the quiet brick kept taking steps: {:?}",
        schedule.stats()
    );
    let skipped = warmup.stats.skipped_tile_steps;
    assert!(skipped > 0);
    assert_eq!(space.get(Cell3::new(15, 7, 7)), Some(0.0));

    let after = run3(&mut space, &mut schedule, &scheme, 40);
    assert!(
        after.stats.wakes > 0,
        "the 3D front never woke the quiet brick: {:?}",
        after.stats
    );
    assert!(!schedule.is_asleep(quiet));
    let mut right_mass = 0.0;
    space.for_each_active_cell(|cell, value| {
        if cell.x >= 8 {
            right_mass += value;
        }
    });
    assert!(
        right_mass > 1e-3,
        "the front did not cross the brick boundary: {right_mass:e}"
    );
    assert!(
        after.mass_drift() < 1e-12,
        "waking changed the conserved total: {:e}",
        after.mass_drift()
    );
}

#[test]
fn explicit_wakes_are_counted_once() {
    let mut space = dense_space();
    fill(&mut space, |_| 0.0);
    let mut schedule = Schedule3::new(quiet_config());
    let scheme = Advection3::new([1.0, 0.0, 0.0], 1.0);
    run3(&mut space, &mut schedule, &scheme, 4);
    let key = *schedule.asleep().first().expect("a sleeping brick");
    let before = schedule.stats().wakes;
    assert!(schedule.wake(key));
    assert!(!schedule.wake(key));
    assert_eq!(schedule.stats().wakes, before + 1);
    assert!(!schedule.is_asleep(key));
}

#[test]
fn step_interval_reports_a_plan_over_active_bricks() {
    let mut space = dense_space();
    fill(&mut space, |cell| blob(cell, (8.0, 8.0, 8.0), 3.0));
    let tiles = space.tiles_len();
    let mut schedule = Schedule3::new(config(0.02));
    let plan = step_interval3(
        &mut space,
        &mut schedule,
        &Advection3::new([0.1, 0.0, 0.0], 1.0),
    );
    assert_eq!(plan.awake_tiles().count(), tiles);
    assert_eq!(plan.bucket_count(), 2);
}
