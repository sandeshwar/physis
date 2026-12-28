//! Conservative 3D advection on the sparse store: mass conservation under
//! mixed time buckets, and equivalence with a dense 3D upwind run.

use physis_space::advect3d::{Advection3, run3};
use physis_space::schedule::ScheduleConfig;
use physis_space::schedule3d::Schedule3;
use physis_space::{Cell3, Space3};

const NX: i64 = 32;
const NY: i64 = 16;
const NZ: i64 = 16;

const VELOCITY: [f64; 3] = [0.5, 0.2, 0.1];
const DT: f64 = 0.1;
const INTERVALS: u32 = 20;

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

fn blob(cell: Cell3, center: (f64, f64, f64), width: f64) -> f64 {
    let dx = cell.x as f64 - center.0;
    let dy = cell.y as f64 - center.1;
    let dz = cell.z as f64 - center.2;
    (-(dx * dx + dy * dy + dz * dz) / (2.0 * width * width)).exp()
}

fn smooth(cell: Cell3) -> f64 {
    blob(cell, (8.0, 8.0, 8.0), 3.0)
}

fn fill(space: &mut Space3, value: impl Fn(Cell3) -> f64) {
    let mut cells = Vec::new();
    space.for_each_active_cell(|cell, _| cells.push(cell));
    for cell in cells {
        space.set(cell, value(cell));
    }
}

/// Fully dense level-0 cover of the `NX x NY x NZ` box.
fn dense_space() -> Space3 {
    let mut space = Space3::new(3).unwrap();
    for tz in 0..(NZ / 8) as u32 {
        for ty in 0..(NY / 8) as u32 {
            for tx in 0..(NX / 8) as u32 {
                space.alloc(0, [tx, ty, tz]).unwrap();
            }
        }
    }
    space
}

/// Mixed hierarchy: one level-1 brick fills `x < 16`, eight level-0 bricks
/// fill the rest, so neighbours cross a resolution boundary.
fn mixed_space() -> Space3 {
    let mut space = Space3::new(3).unwrap();
    space.alloc(1, [0, 0, 0]).unwrap();
    for tz in 0..2 {
        for ty in 0..2 {
            for tx in 0..2 {
                space.alloc(0, [2 + tx, ty, tz]).unwrap();
            }
        }
    }
    space
}

/// Dense 3D first-order upwind reference using the same flux-form stencil as
/// [`physis_space::advect3d`].
fn dense_run(
    initial: impl Fn(Cell3) -> f64,
    velocity: [f64; 3],
    dt: f64,
    dx: f64,
    substeps: u32,
) -> Vec<f64> {
    let nx = NX as usize;
    let ny = NY as usize;
    let nz = NZ as usize;
    let index = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
    let mut values = vec![0.0f64; nx * ny * nz];
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                values[index(x, y, z)] = initial(Cell3::new(x as i64, y as i64, z as i64));
            }
        }
    }
    let factor = dt / dx;
    for _ in 0..substeps {
        let mut next = values.clone();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let here = values[index(x, y, z)];
                    let flux_hi = |other: f64, velocity: f64| {
                        if velocity > 0.0 {
                            velocity * here
                        } else {
                            velocity * other
                        }
                    };
                    let flux_lo = |other: f64, velocity: f64| {
                        if velocity > 0.0 {
                            velocity * other
                        } else {
                            velocity * here
                        }
                    };
                    let fx_hi = if x + 1 < nx {
                        flux_hi(values[index(x + 1, y, z)], velocity[0])
                    } else {
                        0.0
                    };
                    let fx_lo = if x > 0 {
                        flux_lo(values[index(x - 1, y, z)], velocity[0])
                    } else {
                        0.0
                    };
                    let fy_hi = if y + 1 < ny {
                        flux_hi(values[index(x, y + 1, z)], velocity[1])
                    } else {
                        0.0
                    };
                    let fy_lo = if y > 0 {
                        flux_lo(values[index(x, y - 1, z)], velocity[1])
                    } else {
                        0.0
                    };
                    let fz_hi = if z + 1 < nz {
                        flux_hi(values[index(x, y, z + 1)], velocity[2])
                    } else {
                        0.0
                    };
                    let fz_lo = if z > 0 {
                        flux_lo(values[index(x, y, z - 1)], velocity[2])
                    } else {
                        0.0
                    };
                    let balance = fx_hi - fx_lo + fy_hi - fy_lo + fz_hi - fz_lo;
                    next[index(x, y, z)] -= factor * balance;
                }
            }
        }
        values = next;
    }
    values
}

#[test]
fn two_level_schedule_conserves_mass_with_mixed_buckets() {
    let mut space = mixed_space();
    fill(&mut space, smooth);
    let mut schedule = Schedule3::new(config(0.05));
    let report = run3(
        &mut space,
        &mut schedule,
        &Advection3::new(VELOCITY, 1.0),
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
    assert!(
        report.mass_drift() < 1e-12,
        "drift {:e}",
        report.mass_drift()
    );
    // The blob must actually move: mass is conserved, not frozen.
    assert!(space.get(Cell3::new(11, 8, 8)).unwrap() > 1e-3);
}

#[test]
fn conservation_is_independent_of_bucketing() {
    for threshold in [0.0, 1e-3, 1e-2, 1e9] {
        let mut space = dense_space();
        fill(&mut space, smooth);
        let mut schedule = Schedule3::new(config(threshold));
        let report = run3(
            &mut space,
            &mut schedule,
            &Advection3::new(VELOCITY, 1.0),
            INTERVALS,
        );
        assert!(
            report.mass_drift() < 1e-12,
            "threshold {threshold:e}: drift {:e}",
            report.mass_drift()
        );
    }
}

#[test]
fn mixed_hierarchy_matches_a_dense_three_dimensional_run() {
    let mut hierarchical = mixed_space();
    fill(&mut hierarchical, smooth);
    let mut flat = dense_space();
    fill(&mut flat, smooth);

    // All-fine bucketing in both runs: the only variable is the brick layout
    // used to store the same cells.
    let scheme = Advection3::new(VELOCITY, 1.0);
    let mut hierarchy_schedule = Schedule3::new(config(0.0));
    let mut flat_schedule = Schedule3::new(config(0.0));
    run3(
        &mut hierarchical,
        &mut hierarchy_schedule,
        &scheme,
        INTERVALS,
    );
    run3(&mut flat, &mut flat_schedule, &scheme, INTERVALS);

    let mut largest: f64 = 0.0;
    flat.for_each_active_cell(|cell, expected| {
        let actual = hierarchical.get(cell).unwrap();
        largest = largest.max((actual - expected).abs());
    });
    assert!(
        largest < 1e-13,
        "3D brick layout changed the solution by {largest:e}"
    );

    // And the dense reference agrees with the sparse mixed-hierarchy run.
    let reference = dense_run(
        smooth,
        VELOCITY,
        DT,
        1.0,
        INTERVALS * flat_schedule.master_substeps(),
    );
    let mut largest_dense: f64 = 0.0;
    flat.for_each_active_cell(|cell, _| {
        let index =
            ((cell.z as usize) * NY as usize + cell.y as usize) * NX as usize + cell.x as usize;
        let actual = hierarchical.get(cell).unwrap();
        largest_dense = largest_dense.max((actual - reference[index]).abs());
    });
    assert!(
        largest_dense < 1e-13,
        "sparse 3D run differs from the dense reference by {largest_dense:e}"
    );
}

#[test]
fn four_buckets_consume_four_levels_and_stay_conserved() {
    let mut space = dense_space();
    // A corner-centred exponential gives each brick a distinct peak gradient,
    // so the four buckets each receive work.
    fill(&mut space, |cell| {
        (-((cell.x + cell.y + cell.z) as f64) / 8.0).exp()
    });
    let mut schedule = Schedule3::with_buckets(config(0.06), 4);
    let scheme = Advection3::new(VELOCITY, 1.0);
    let report = run3(&mut space, &mut schedule, &scheme, 10);

    assert_eq!(schedule.bucket_levels(), 4);
    assert_eq!(schedule.master_substeps(), 8);
    assert_eq!(report.stats.active_buckets(), 4);
    assert!(
        report.mass_drift() < 1e-12,
        "four buckets drifted {:e}",
        report.mass_drift()
    );
    assert!(report.stats.work().saved_fraction() > 0.3);
}

#[test]
fn closed_domain_keeps_every_drop_of_mass() {
    let mut space = dense_space();
    fill(&mut space, |cell| {
        if (10..14).contains(&cell.x) && (4..8).contains(&cell.y) && (4..8).contains(&cell.z) {
            1.0
        } else {
            0.0
        }
    });
    let mut schedule = Schedule3::new(config(1e-9));
    let report = run3(
        &mut space,
        &mut schedule,
        &Advection3::new([1.0, 0.0, 0.0], 1.0),
        INTERVALS,
    );
    assert_eq!(report.mass_start, 64.0);
    assert!(report.mass_drift() < 1e-12);
}

#[test]
fn mid_interval_woken_brick_refreshes_fluxes_and_accounts_work() {
    let mut space = Space3::new(2).unwrap();
    space.alloc(0, [0, 0, 0]).unwrap();
    space.alloc(0, [1, 0, 0]).unwrap();
    // Keep brick 0 awake with a pulse well left of the boundary so brick 1 sleeps.
    space.set(Cell3::new(2, 3, 3), 1.0);
    let cfg = ScheduleConfig {
        dt: 0.25,
        fine_activity: 0.5,
        sleep_activity: 1e-9,
        sleep_after: 1,
        wake_flux: 0.0,
    };
    let mut schedule = Schedule3::with_buckets(cfg, 4);
    run3(
        &mut space,
        &mut schedule,
        &Advection3::new([0.0, 0.0, 0.0], 1.0),
        1,
    );
    assert!(schedule.is_asleep(physis_space::Key3::new(0, [1, 0, 0])));
    assert!(!schedule.is_asleep(physis_space::Key3::new(0, [0, 0, 0])));

    // Put mass at (6, 3, 3) so brick 1 wakes mid-interval on substep 1 and
    // must advect past its entry cell (x = 8) inside that same interval.
    space.set(Cell3::new(6, 3, 3), 1.0);
    let report = run3(
        &mut space,
        &mut schedule,
        &Advection3::new([1.0, 0.0, 0.0], 1.0),
        1,
    );
    assert!(!schedule.is_asleep(physis_space::Key3::new(0, [1, 0, 0])));
    let past_entry = space.get(Cell3::new(9, 3, 3)).unwrap();
    assert!(
        past_entry > 1e-6,
        "woken 3D brick froze interior fluxes: cell (9, 3, 3) = {past_entry}"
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
#[should_panic(expected = "advection velocity must be finite")]
fn step_interval3_rejects_nan_velocity() {
    let mut space = Space3::new(1).unwrap();
    space.alloc(0, [0, 0, 0]).unwrap();
    let mut schedule = Schedule3::new(config(1.0));
    let _ = physis_space::advect3d::step_interval3(
        &mut space,
        &mut schedule,
        &Advection3::new([f64::NAN, 0.0, 0.0], 1.0),
    );
}

#[test]
#[should_panic(expected = "cell size dx must be finite and positive")]
fn step_interval3_rejects_non_positive_dx() {
    let mut space = Space3::new(1).unwrap();
    space.alloc(0, [0, 0, 0]).unwrap();
    let mut schedule = Schedule3::new(config(1.0));
    let _ = physis_space::advect3d::step_interval3(
        &mut space,
        &mut schedule,
        &Advection3::new([1.0, 0.0, 0.0], -1.0),
    );
}

#[test]
fn a_flux_below_the_wake_threshold_cannot_drain_an_awake_tile() {
    let mut space = Space3::new(1).unwrap();
    space.alloc(0, [0, 0, 0]).unwrap();
    space.alloc(0, [0, 0, 1]).unwrap();
    space.set(Cell3::new(0, 0, 6), 1.);
    let mut schedule = Schedule3::new(ScheduleConfig {
        sleep_activity: 1e-9,
        sleep_after: 1,
        wake_flux: 0.2,
        ..config(1e-6)
    });
    let report = run3(
        &mut space,
        &mut schedule,
        &Advection3::new([0., 0., 1.], 1.),
        1,
    );
    assert!(schedule.is_asleep(physis_space::Key3::new(0, [0, 0, 1])));
    assert!(report.mass_drift() < 1e-14, "{report:?}");
}
