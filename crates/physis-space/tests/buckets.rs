//! N-bucket time stepping and the refinement trigger.
//!
//! Four buckets on a case with a fast central blob and a calm surround: the
//! distribution has to use more than two buckets, mass must stay conserved to
//! rounding, and the work saved is measured against the same assignment run at
//! the finest `dt`. The refinement trigger has to flag a hot spot, leave a flat
//! region alone, and clear itself once a decaying Gaussian diffuses below the
//! threshold.

mod support;

use std::time::{Duration, Instant};

use physis_space::advect::{Advection, run, step_interval};
use physis_space::schedule::{
    RefineMeasure, Schedule, ScheduleConfig, ScheduleStats, max_gradient,
};
use physis_space::{Cell, Key, Space, Tile};
use support::{DOMAIN, blob, dense_cover, fill};

const VELOCITY: [f64; 2] = [1.0, 0.2];
/// Bucket 3 steps with `8 * DT = 0.4`, inside the two-dimensional upwind limit.
const DT: f64 = 0.05;
const BUCKETS: u8 = 4;
const INTERVALS: u32 = 40;

fn config(fine_activity: f64) -> ScheduleConfig {
    ScheduleConfig {
        dt: DT,
        fine_activity,
        // Never sleep: this file is about bucketing and refinement.
        sleep_activity: -1.0,
        sleep_after: u32::MAX,
        wake_flux: 0.0,
    }
}

fn centre() -> (f64, f64) {
    ((DOMAIN / 2) as f64, (DOMAIN / 2) as f64)
}

/// A compact, fast central blob plus a much weaker, wide background bump.
fn fast_centre_and_calm_surround(cell: Cell) -> f64 {
    blob(cell, centre(), 4.0) + 0.002 * blob(cell, (14.0, 48.0), 12.0)
}

fn four_bucket_space() -> Space {
    let mut space = Space::new(3).unwrap();
    dense_cover(&mut space);
    fill(&mut space, fast_centre_and_calm_surround);
    space
}

fn plan_with_activity(space: &Space, schedule: &mut Schedule) -> physis_space::schedule::Plan {
    schedule.plan_interval(space, &mut |key, tile| max_gradient(space, *key, tile))
}

#[test]
fn four_buckets_conserve_mass_with_a_fast_centre() {
    let mut space = four_bucket_space();
    let mass_start = space.total();
    let mut schedule = Schedule::with_buckets(config(6e-2), BUCKETS);
    let scheme = Advection::new(VELOCITY, 1.0);
    let tiles = space.tiles_len();

    let mut widest = 0usize;
    let mut per_bucket = [0u64; physis_space::schedule::MAX_BUCKETS];
    for _ in 0..INTERVALS {
        let plan = step_interval(&mut space, &mut schedule, &scheme);
        assert_eq!(plan.bucket_count(), usize::from(BUCKETS));
        let mut used = 0;
        for (bucket, tally) in per_bucket.iter_mut().enumerate().take(usize::from(BUCKETS)) {
            let count = plan.bucket(bucket).len() as u64;
            *tally += count;
            used += usize::from(count > 0);
        }
        assert_eq!(plan.awake_tiles().count(), tiles);
        widest = widest.max(used);
    }

    let drift = (space.total() - mass_start).abs() / mass_start;
    println!(
        "buckets={BUCKETS} intervals={INTERVALS} mass drift={drift:e} \
         tiles/interval(last)={:?} steps/bucket={:?}",
        schedule.stats().tiles_per_bucket(),
        schedule.stats().bucket_tile_steps,
    );
    assert!(
        drift < 1e-12,
        "four buckets lost mass: drift {drift:e}, per-bucket {per_bucket:?}"
    );
    assert!(
        widest > 2,
        "the run only ever used {widest} buckets: per-bucket {per_bucket:?}"
    );
    assert_eq!(
        schedule.stats().active_buckets(),
        4,
        "expected work in every bucket: {:?}",
        schedule.stats().bucket_tile_steps
    );
    // The blob must actually move, not just stay conserved in place.
    let moved = Cell::new((DOMAIN / 2) + 3, (DOMAIN / 2) + 1);
    assert!(space.get(moved).unwrap() > 1e-6, "the blob never advanced");
    // And the mixed-bucket update must stay bounded: no double counting.
    space.for_each_active_cell(|cell, value| {
        assert!(
            value.is_finite() && (-0.05..=1.05).contains(&value),
            "four-bucket run left cell {cell:?} at {value}"
        );
    });
}

#[test]
fn work_saved_is_measured_against_the_all_finest_run() {
    let intervals = 10;
    let finest_per_interval = u64::from(schedule_substeps(BUCKETS));
    let tiles = (DOMAIN * DOMAIN / 64) as u64;

    let (bucketed_wall, bucketed) = best_wall_clock(|| run_case(6e-2, intervals));
    // `fine_activity == 0` puts every brick in the finest bucket.
    let (all_fine_wall, all_fine) = best_wall_clock(|| run_case(0.0, intervals));

    let report = bucketed.work();
    let counterfactual = tiles * u64::from(intervals) * finest_per_interval;
    assert_eq!(report.all_finest_tile_steps, counterfactual);
    assert_eq!(report.actual_tile_steps, bucketed.total_tile_steps());
    assert_eq!(report.active_buckets(), 4);
    assert!(
        report.saved_fraction() > 0.5,
        "bucketing saved only {:.3} of fine steps",
        report.saved_fraction()
    );

    // The all-finest run is the counterfactual itself: every brick in bucket 0.
    assert_eq!(all_fine.total_tile_steps(), counterfactual);
    assert_eq!(all_fine.work().saved_fraction(), 0.0);

    println!(
        "buckets={BUCKETS} intervals={intervals} tiles/interval={:?} steps/bucket={:?}\n  \
         actual={} all-fine={} saved={:.1}% ({} steps)\n  \
         wall bucketed={bucketed_wall:?} all-fine={all_fine_wall:?} \
         ratio={:.2}",
        report.tiles_per_bucket(),
        report.bucket_steps,
        report.actual_tile_steps,
        report.all_finest_tile_steps,
        100.0 * report.saved_fraction(),
        report.saved_tile_steps(),
        bucketed_wall.as_secs_f64() / all_fine_wall.as_secs_f64(),
    );

    assert!(
        bucketed_wall < all_fine_wall,
        "bucketed run ({bucketed_wall:?}) was not faster than all-fine ({all_fine_wall:?})"
    );
}

fn schedule_substeps(buckets: u8) -> u32 {
    1u32 << (buckets - 1)
}

/// One fresh four-bucket run over the fast-centre case.
fn run_case(fine_activity: f64, intervals: u32) -> ScheduleStats {
    let mut space = four_bucket_space();
    let mut schedule = Schedule::with_buckets(config(fine_activity), BUCKETS);
    let scheme = Advection::new(VELOCITY, 1.0);
    for _ in 0..intervals {
        step_interval(&mut space, &mut schedule, &scheme);
    }
    *schedule.stats()
}

/// Runs `body` three times and keeps the fastest result.
fn best_wall_clock<T>(mut body: impl FnMut() -> T) -> (Duration, T) {
    let mut best: Option<(Duration, T)> = None;
    for _ in 0..3 {
        let start = Instant::now();
        let out = body();
        let elapsed = start.elapsed();
        if best.as_ref().is_none_or(|(time, _)| elapsed < *time) {
            best = Some((elapsed, out));
        }
    }
    best.expect("three runs")
}

fn gaussian(space: &mut Space, amplitude: f64, width: f64) {
    let (cx, cy) = centre();
    fill(space, |cell| amplitude * blob(cell, (cx, cy), width));
}

fn refinement_domain() -> Space {
    let mut space = Space::new(3).unwrap();
    dense_cover(&mut space);
    gaussian(&mut space, 1.0, 1.5);
    space
}

#[test]
fn refinement_trigger_flags_a_hot_spot_and_not_a_flat_region() {
    let space = refinement_domain();
    let mut schedule = Schedule::new(config(6e-2)).with_refinement(5e-2);
    let plan = plan_with_activity(&space, &mut schedule);

    assert!(plan.refine.enabled());
    assert_eq!(plan.refine.measure, RefineMeasure::Gradient);
    assert_eq!(plan.refine.evaluated, space.tiles_len());
    assert!(plan.refine.recommends_refinement());
    // Strongest indicator first.
    assert!(
        plan.refine
            .candidates
            .windows(2)
            .all(|pair| pair[0].measured >= pair[1].measured)
    );

    let hot = space.key_of(0, Cell::new(DOMAIN / 2, DOMAIN / 2)).unwrap();
    let flat = space.key_of(0, Cell::new(DOMAIN - 4, DOMAIN - 4)).unwrap();
    let keys: Vec<Key> = plan.refine.keys().collect();
    assert!(
        keys.contains(&hot),
        "hot brick {hot:?} was not flagged: {:?}",
        plan.refine.candidates
    );
    assert!(
        !keys.contains(&flat),
        "flat brick {flat:?} was flagged: {:?}",
        plan.refine.candidates
    );
    // Only bricks within the Gaussian's reach may be flagged.
    for candidate in &plan.refine.candidates {
        assert!(
            candidate.measured > 5e-2,
            "candidate below the threshold: {candidate:?}"
        );
    }
    assert_eq!(
        schedule.stats().refine_flags,
        plan.refine.candidates.len() as u64,
        "flags are counted"
    );
    // Nothing was split: the space is untouched.
    assert_eq!(plan.awake_tiles().count(), space.tiles_len());
}

#[test]
fn a_residual_projection_drives_the_trigger_instead_of_the_gradient() {
    let space = refinement_domain();
    let mut schedule = Schedule::new(config(6e-2)).with_refinement(0.5);
    // Projected amplitude: high inside the Gaussian, zero on the flat field.
    let plan = {
        let space_ref = &space;
        let mut activity = |key: &Key, tile: &Tile| max_gradient(space_ref, *key, tile);
        let mut projection =
            |_key: &Key, tile: &Tile| tile.values().iter().copied().fold(0.0, f64::max);
        schedule.plan_interval_projected(space_ref, &mut activity, &mut projection)
    };
    assert_eq!(plan.refine.measure, RefineMeasure::Residual);
    let hot = space.key_of(0, Cell::new(DOMAIN / 2, DOMAIN / 2)).unwrap();
    let flat = space.key_of(0, Cell::new(DOMAIN - 4, DOMAIN - 4)).unwrap();
    assert!(
        plan.refine.keys().any(|key| key == hot),
        "projection did not flag the hot brick: {:?}",
        plan.refine.candidates
    );
    assert!(!plan.refine.keys().any(|key| key == flat));
    assert!(
        plan.refine
            .candidates
            .iter()
            .all(|candidate| candidate.measured > 0.5),
        "every projected candidate must clear the threshold"
    );
}

#[test]
fn refinement_flag_clears_as_the_hot_spot_diffuses_away() {
    let mut space = Space::new(3).unwrap();
    dense_cover(&mut space);
    gaussian(&mut space, 1.0, 2.0);

    let threshold = 2e-2;
    let mut schedule = Schedule::new(config(6e-2)).with_refinement(threshold);

    let first = plan_with_activity(&space, &mut schedule);
    assert!(
        first.refine.recommends_refinement(),
        "a fresh Gaussian was not flagged at all"
    );
    let mut peak = first.refine.strongest().unwrap().measured;
    let mut streak = 0;

    for step in 0..200 {
        // Explicit diffusion plus slow decay: a Gaussian that spreads and fades.
        diffuse(&mut space, 0.15);
        decay(&mut space, 0.95);
        let plan = plan_with_activity(&space, &mut schedule);
        match plan.refine.strongest() {
            Some(strongest) => {
                assert!(
                    strongest.measured <= peak + 1e-12,
                    "the indicator grew at step {step}: {} > {peak}",
                    strongest.measured
                );
                peak = strongest.measured;
                streak = 0;
            }
            None => {
                assert!(
                    peak < threshold * 4.0,
                    "the flag vanished while the hot spot was still hot ({peak})"
                );
                streak += 1;
                assert!(
                    streak <= 20,
                    "the flag came back after clearing: {:?}",
                    plan.refine.candidates
                );
                if streak >= 10 {
                    return;
                }
            }
        }
    }
    panic!("the refinement flag never cleared; peak indicator {peak}");
}

/// Conservative explicit diffusion with `k = dt_diff / dx^2` (stable for
/// `k <= 0.25`), so the Gaussian genuinely spreads.
fn diffuse(space: &mut Space, k: f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    let mut deltas = Vec::with_capacity(cells.len());
    for cell in cells {
        let here = space.get(cell).unwrap_or(0.0);
        let laplacian: f64 = space
            .cell_neighbours(cell)
            .iter()
            .flatten()
            .map(|(_, value)| *value - here)
            .sum();
        deltas.push((cell, k * laplacian));
    }
    for (cell, delta) in deltas {
        space.add(cell, delta);
    }
}

fn decay(space: &mut Space, factor: f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    for cell in cells {
        let value = space.get(cell).unwrap_or(0.0);
        space.set(cell, value * factor);
    }
}

#[test]
fn three_buckets_consume_three_levels_and_stay_conserved() {
    let mut space = four_bucket_space();
    let mut schedule = Schedule::with_buckets(config(3e-2), 3);
    let scheme = Advection::new(VELOCITY, 1.0);
    let report = run(&mut space, &mut schedule, &scheme, 20);

    assert_eq!(schedule.bucket_levels(), 3);
    assert_eq!(schedule.master_substeps(), 4);
    assert_eq!(report.stats.active_buckets(), 3);
    assert!(
        report.mass_drift() < 1e-12,
        "three buckets drifted {:e}",
        report.mass_drift()
    );
    assert!(report.stats.work().saved_fraction() > 0.3);
}

#[test]
fn bucket_assignment_respects_the_step_budget() {
    let two_config = ScheduleConfig {
        dt: 0.2,
        fine_activity: 1e-2,
        sleep_activity: -1.0,
        sleep_after: u32::MAX,
        wake_flux: 0.0,
    };
    let two = Schedule::with_buckets(two_config, 2);
    for activity in [0.0, 1e-6, 5e-3, 9.9e-3, 1e-2, 1.0, 1e6] {
        let expected = usize::from(activity <= 5e-3);
        assert_eq!(
            two.bucket_for_activity(activity),
            expected,
            "two-level bucket for activity {activity:e}"
        );
    }

    let four = Schedule::with_buckets(two_config, 4);
    assert_eq!(four.bucket_for_activity(1e-2), 0);
    assert_eq!(four.bucket_for_activity(7e-3), 0);
    assert_eq!(four.bucket_for_activity(3e-3), 1);
    assert_eq!(four.bucket_for_activity(2.5e-3), 2);
    assert_eq!(four.bucket_for_activity(2.5e-3_f64.next_up()), 1);
    assert_eq!(four.bucket_for_activity(1e-3), 3);
    assert_eq!(four.bucket_for_activity(0.0), 3);
    // Negative or NaN activity is as quiet as it gets: coarsest bucket.
    assert_eq!(four.bucket_for_activity(f64::NEG_INFINITY), 3);
    assert_eq!(four.bucket_dt(3), 8.0 * two_config.dt);
    assert_eq!(four.master_substeps(), 8);
    assert_eq!(four.bucket_period(2), 4);
}

#[test]
#[should_panic(expected = "2..=4 buckets")]
fn more_than_four_buckets_is_rejected() {
    let _ = Schedule::with_buckets(config(1e-2), 5);
}

#[test]
#[should_panic(expected = "2..=4 buckets")]
fn a_single_bucket_is_rejected() {
    let _ = Schedule::with_buckets(config(1e-2), 1);
}

#[test]
fn refinement_is_off_unless_configured_and_never_mutates_the_space() {
    let space = refinement_domain();
    let before_total = space.total();
    let tiles = space.tiles_len();
    let mut schedule = Schedule::with_buckets(config(6e-2), BUCKETS);
    let plan = plan_with_activity(&space, &mut schedule);
    assert!(!plan.refine.enabled());
    assert!(!plan.refine.recommends_refinement());
    assert_eq!(plan.refine.evaluated, 0);

    schedule.set_refine_threshold(Some(5e-2));
    let flagged = plan_with_activity(&space, &mut schedule);
    assert!(flagged.refine.recommends_refinement());
    // A recommendation only: no split, no value change.
    assert_eq!(space.tiles_len(), tiles);
    assert_eq!(space.total(), before_total);

    schedule.set_refine_threshold(None);
    let quiet = plan_with_activity(&space, &mut schedule);
    assert!(!quiet.refine.recommends_refinement());
}
