//! Analytical sleep and wake: an undisturbed half of the domain stops taking
//! tile-steps, and wakes without disturbing the conserved total when a front
//! crosses into it.

mod support;

use physis_space::advect::{Advection, SUBSTEPS, run};
use physis_space::schedule::{Schedule, ScheduleConfig};
use physis_space::{Cell, Key, Space};

/// The quiescent half starts here; the front is carried rightwards into it.
const MIDPOINT: i64 = 40;
/// Injected mass: a 4x4 block of unit cells.
const INJECTED: f64 = 16.0;

fn config() -> ScheduleConfig {
    ScheduleConfig {
        dt: 0.1,
        fine_activity: 1e-6,
        sleep_activity: 1e-9,
        sleep_after: 2,
        wake_flux: 0.0,
    }
}

fn domain() -> Space {
    let mut space = Space::new(3).unwrap();
    space.alloc_rect(0, [0, 0], [7, 0]).expect("64x8 domain");
    // Compact block, so the quiet half is exactly zero rather than a tail.
    support::fill(&mut space, |cell| {
        if (6..10).contains(&cell.x) && (2..6).contains(&cell.y) {
            1.0
        } else {
            0.0
        }
    });
    space
}

fn quiet_half(space: &Space) -> Vec<Key> {
    space
        .iter_active_tiles()
        .filter(|(_, tile)| tile.origin().x >= MIDPOINT)
        .map(|(key, _)| *key)
        .collect()
}

fn mass_right_of_midpoint(space: &Space) -> f64 {
    let mut mass = 0.0;
    space.for_each_active_cell(|cell, value| {
        if cell.x >= MIDPOINT {
            mass += value;
        }
    });
    mass
}

#[test]
fn quiescent_half_stops_taking_tile_steps() {
    let mut space = domain();
    let mut schedule = Schedule::new(config());
    let scheme = Advection::new([1.0, 0.0], 1.0);

    let warmup = run(&mut space, &mut schedule, &scheme, 8);
    assert!(warmup.stats.sleeps > 0, "no brick ever slept");

    let quiet = quiet_half(&space);
    assert_eq!(quiet.len(), 3);
    for key in &quiet {
        assert!(
            schedule.is_asleep(*key),
            "quiet brick {key:?} kept taking steps: {:?}",
            schedule.stats()
        );
    }
    let skipped = warmup.stats.skipped_tile_steps;
    assert!(skipped > 0, "scheduler recorded no skipped tile-steps");

    // The untouched far side is frozen bit for bit.
    assert_eq!(space.get(Cell::new(60, 4)), Some(0.0));

    // Two more intervals, still before the front: sleeping bricks take exactly
    // zero steps while the counter advances by two substeps per sleeping brick.
    let quiet_stats = run(&mut space, &mut schedule, &scheme, 2);
    let added = quiet_stats.stats.skipped_tile_steps - skipped;
    let expected = u64::try_from(quiet.len()).unwrap() * u64::from(SUBSTEPS) * 2;
    assert!(
        added >= expected,
        "quiet half consumed steps: {added} skipped, expected at least {expected}"
    );
    for key in &quiet {
        assert!(schedule.is_asleep(*key));
    }
    assert_eq!(space.get(Cell::new(60, 4)), Some(0.0));
    assert!(quiet_stats.mass_drift() < 1e-12);
}

#[test]
fn a_front_wakes_the_sleeping_half_and_mass_is_untouched() {
    let mut space = domain();
    let mass_before = space.total();
    assert_eq!(mass_before, INJECTED);
    let mut schedule = Schedule::new(config());
    let scheme = Advection::new([1.0, 0.0], 1.0);

    let warmup = run(&mut space, &mut schedule, &scheme, 8);
    assert!(warmup.stats.skipped_tile_steps > 0);
    assert!(mass_right_of_midpoint(&space) < 1e-12);
    let asleep_before = schedule.asleep();
    assert!(!asleep_before.is_empty());

    let after = run(&mut space, &mut schedule, &scheme, 180);
    assert!(
        after.stats.wakes > 0,
        "the front never woke the sleeping half: {:?}",
        after.stats
    );
    assert!(
        asleep_before.iter().any(|key| !schedule.is_asleep(*key)),
        "all bricks slept through the front"
    );
    assert!(
        mass_right_of_midpoint(&space) > 1e-3,
        "the front did not cross into the sleeping half"
    );
    let drift = (after.mass_end - mass_before).abs() / mass_before;
    println!(
        "sleep/wake run: {} intervals, {} skipped, {} sleeps, {} wakes; \
         final mass {:.15} against {}, relative drift {:.3e}",
        after.stats.intervals,
        after.stats.skipped_tile_steps,
        after.stats.sleeps,
        after.stats.wakes,
        after.mass_end,
        INJECTED,
        drift
    );
    assert!(
        drift < 1e-12,
        "waking changed the conserved total: {drift:e}"
    );
    assert!((after.mass_end - INJECTED).abs() < 1e-12);
    assert!(space.get(Cell::new(46, 4)).unwrap() > 1e-3);
}

#[test]
fn explicit_wakes_are_counted_once() {
    let mut space = domain();
    let mut schedule = Schedule::new(config());
    let scheme = Advection::new([1.0, 0.0], 1.0);
    run(&mut space, &mut schedule, &scheme, 8);
    let key = *schedule.asleep().first().expect("a sleeping brick");
    let before = schedule.stats().wakes;
    assert!(schedule.wake(key));
    assert!(!schedule.wake(key));
    assert_eq!(schedule.stats().wakes, before + 1);
    assert!(!schedule.is_asleep(key));
}

#[test]
fn a_flux_below_the_wake_threshold_cannot_drain_an_awake_tile() {
    let mut space = Space::new(1).unwrap();
    space.alloc_rect(0, [0, 0], [1, 0]).unwrap();
    space.set(Cell::new(6, 0), 1.);
    let mut schedule = Schedule::new(ScheduleConfig {
        sleep_after: 1,
        wake_flux: 0.2,
        ..config()
    });
    let report = run(&mut space, &mut schedule, &Advection::new([1., 0.], 1.), 1);
    assert!(schedule.is_asleep(Key::new(0, [1, 0])));
    assert!(report.mass_drift() < 1e-14, "{report:?}");
}

#[test]
fn mid_interval_woken_brick_refreshes_fluxes_and_accounts_work() {
    let mut woken_space = Space::new(2).unwrap();
    woken_space.alloc_rect(0, [0, 0], [1, 0]).unwrap();
    // Keep brick 0 awake with a pulse well left of the boundary so brick 1 sleeps.
    woken_space.set(Cell::new(2, 3), 1.0);
    let cfg = ScheduleConfig {
        dt: 0.25,
        fine_activity: 0.5,
        sleep_activity: 1e-9,
        sleep_after: 1,
        wake_flux: 0.0,
    };
    let mut schedule = Schedule::with_buckets(cfg, 4);
    run(
        &mut woken_space,
        &mut schedule,
        &Advection::new([0.0, 0.0], 1.0),
        1,
    );
    assert!(schedule.is_asleep(Key::new(0, [1, 0])));
    assert!(!schedule.is_asleep(Key::new(0, [0, 0])));

    // Put mass at (6, 3) (one cell left of the shared face) so brick 1 wakes
    // mid-interval on substep 1 (not substep 0) and must advect past its entry
    // cell (x = 8) inside that same 8-substep interval.
    woken_space.set(Cell::new(6, 3), 1.0);
    let report = run(
        &mut woken_space,
        &mut schedule,
        &Advection::new([1.0, 0.0], 1.0),
        1,
    );
    assert!(!schedule.is_asleep(Key::new(0, [1, 0])));
    let past_entry = woken_space.get(Cell::new(9, 3)).unwrap();
    assert!(
        past_entry > 1e-6,
        "woken brick froze interior fluxes: cell (9, 3) = {past_entry}"
    );
    assert!(
        report.stats.total_tile_steps() <= report.stats.all_finest_tile_steps,
        "actual steps {} exceeded all_finest {}",
        report.stats.total_tile_steps(),
        report.stats.all_finest_tile_steps
    );
    assert!(report.mass_drift() < 1e-12, "drift {}", report.mass_drift());
}

#[test]
#[should_panic(expected = "cell size dx must be finite and positive")]
fn step_interval_rejects_non_positive_dx() {
    let mut space = Space::new(1).unwrap();
    space.alloc(0, [0, 0]).unwrap();
    let mut schedule = Schedule::new(config());
    let _ = physis_space::advect::step_interval(
        &mut space,
        &mut schedule,
        &Advection::new([1.0, 0.0], 0.0),
    );
}

#[test]
#[should_panic(expected = "advection velocity must be finite")]
fn step_interval_rejects_nan_velocity() {
    let mut space = Space::new(1).unwrap();
    space.alloc(0, [0, 0]).unwrap();
    let mut schedule = Schedule::new(config());
    let _ = physis_space::advect::step_interval(
        &mut space,
        &mut schedule,
        &Advection::new([f64::NAN, 0.0], 1.0),
    );
}

#[test]
#[should_panic(expected = "time step dt must be finite and non-negative")]
fn step_interval_rejects_negative_dt() {
    let mut space = Space::new(1).unwrap();
    space.alloc(0, [0, 0]).unwrap();
    let mut schedule = Schedule::new(ScheduleConfig {
        dt: -0.1,
        ..config()
    });
    let _ = physis_space::advect::step_interval(
        &mut space,
        &mut schedule,
        &Advection::new([1.0, 0.0], 1.0),
    );
}
