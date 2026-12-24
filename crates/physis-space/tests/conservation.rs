//! Conservative advection on the sparse store: exact mass conservation under
//! two-level time stepping, and brick layout independence.

mod support;

use physis_space::advect::{Advection, run};
use physis_space::schedule::{Schedule, ScheduleConfig};
use physis_space::{Cell, Space};
use support::{DOMAIN, Rng, blob, dense_cover, fill, random_cover};

const VELOCITY: [f64; 2] = [1.0, 0.2];
const DT: f64 = 0.2;
const INTERVALS: u32 = 40;

fn config(fine_activity: f64) -> ScheduleConfig {
    ScheduleConfig {
        dt: DT,
        fine_activity,
        // Never sleep in these runs.
        sleep_activity: -1.0,
        sleep_after: u32::MAX,
        wake_flux: 0.0,
    }
}

fn centre() -> (f64, f64) {
    ((DOMAIN / 2) as f64, (DOMAIN / 2) as f64)
}

fn smooth(cell: Cell) -> f64 {
    blob(cell, centre(), 9.0) + 0.3 * blob(cell, (12.0, 50.0), 4.0)
}

#[test]
fn two_level_schedule_conserves_mass_with_mixed_buckets() {
    let mut space = Space::new(3).unwrap();
    dense_cover(&mut space);
    fill(&mut space, smooth);

    // Tiles under the blob are fine, the quiet far field is coarse.
    let mut schedule = Schedule::new(config(1e-2));
    let report = run(
        &mut space,
        &mut schedule,
        &Advection::new(VELOCITY, 1.0),
        INTERVALS,
    );

    assert!(
        report.stats.fine_tile_steps > 0,
        "expected fine bucket work: {:?}",
        report.stats
    );
    assert!(
        report.stats.coarse_tile_steps > 0,
        "expected coarse bucket work: {:?}",
        report.stats
    );
    println!(
        "mixed-bucket relative mass drift: {:.3e}",
        report.mass_drift()
    );
    assert!(
        report.mass_drift() < 1e-12,
        "drift {:e}",
        report.mass_drift()
    );
    // The blob must actually move: mass is conserved, not frozen.
    assert!(space.get(Cell::new(40, 33)).unwrap() > 1e-3);
}

#[test]
fn conservation_is_independent_of_bucketing() {
    let drifts: Vec<f64> = [0.0, 1e-3, 1e-2, 1e9]
        .iter()
        .map(|&threshold| {
            let mut space = Space::new(3).unwrap();
            dense_cover(&mut space);
            fill(&mut space, smooth);
            let mut schedule = Schedule::new(config(threshold));
            let report = run(
                &mut space,
                &mut schedule,
                &Advection::new(VELOCITY, 1.0),
                INTERVALS,
            );
            report.mass_drift()
        })
        .collect();
    for drift in &drifts {
        assert!(*drift < 1e-12, "drift {drift:e} in {drifts:?}");
    }
}

#[test]
fn mixed_hierarchy_matches_a_level_zero_only_run() {
    for seed in [9, 31, 404] {
        let mut rng = Rng::new(seed);
        let mut hierarchical = Space::new(3).unwrap();
        random_cover(&mut hierarchical, &mut rng);
        fill(&mut hierarchical, smooth);

        let mut flat = Space::new(3).unwrap();
        dense_cover(&mut flat);
        fill(&mut flat, smooth);

        // Same all-fine bucketing in both runs, so the only variable is the
        // brick layout used to store identical cells.
        let mut hierarchy_schedule = Schedule::new(config(0.0));
        let mut flat_schedule = Schedule::new(config(0.0));
        let scheme = Advection::new(VELOCITY, 1.0);
        run(
            &mut hierarchical,
            &mut hierarchy_schedule,
            &scheme,
            INTERVALS,
        );
        run(&mut flat, &mut flat_schedule, &scheme, INTERVALS);

        let mut largest: f64 = 0.0;
        for ((x, y), expected) in support::snapshot(&flat) {
            let actual = hierarchical.get(Cell::new(x, y)).unwrap();
            largest = largest.max((actual - expected).abs());
        }
        assert!(
            largest < 1e-13,
            "seed {seed}: layout changed the solution by {largest:e}"
        );
    }
}

#[test]
fn closed_domain_keeps_every_drop_of_mass() {
    // A pure rightward translation with no-flux walls: total mass must be
    // exactly the initial mass after many intervals.
    let mut space = Space::new(3).unwrap();
    dense_cover(&mut space);
    fill(&mut space, |cell| {
        if (10..14).contains(&cell.x) && (10..14).contains(&cell.y) {
            1.0
        } else {
            0.0
        }
    });
    let mut schedule = Schedule::new(config(1e-9));
    let report = run(
        &mut space,
        &mut schedule,
        &Advection::new([1.0, 0.0], 1.0),
        INTERVALS,
    );
    assert_eq!(report.mass_start, 16.0);
    assert!(report.mass_drift() < 1e-12);
}
