//! Stability is independent of scalar amplitude. A newly active tile must
//! refresh its fluxes at each fine tick, including inside the first interval.
use physis_space::advect::{Advection, step_interval};
use physis_space::advect3d::{Advection3, step_interval3};
use physis_space::schedule::{Schedule, ScheduleConfig};
use physis_space::schedule3d::Schedule3;
use physis_space::{Cell, Cell3, Space, Space3};

#[test]
fn woken_tiles_match_four_upwind_steps() {
    let config = ScheduleConfig {
        sleep_after: 1,
        ..Default::default()
    };
    let mut a = Space::new(3).unwrap();
    let mut b = Space3::new(3).unwrap();
    a.alloc_rect(0, [0, 0], [1, 0]).unwrap();
    b.alloc_rect(0, [0, 0, 0], [1, 0, 0]).unwrap();
    a.set(Cell::new(6, 0), 1.);
    b.set(Cell3::new(6, 0, 0), 1.);
    let mut s = Schedule::with_buckets(config, 3);
    let mut t = Schedule3::with_buckets(config, 3);
    assert_eq!(
        step_interval(&mut a, &mut s, &Advection::new([1., 0.], 1.)).asleep,
        1
    );
    assert_eq!(
        step_interval3(&mut b, &mut t, &Advection3::new([1., 0., 0.], 1.)).asleep,
        1
    );
    for stats in [s.stats(), t.stats()] {
        assert_eq!(stats.all_finest_tile_steps, 7);
        assert_eq!(stats.finest_equivalent_steps(), 7);
        assert_eq!(stats.skipped(), 1);
    }
    for (x, expected) in (6..11).zip([0.4096, 0.4096, 0.1536, 0.0256, 0.0016]) {
        assert!((a.get(Cell::new(x, 0)).unwrap() - expected).abs() < 1e-14);
        assert!((b.get(Cell3::new(x, 0, 0)).unwrap() - expected).abs() < 1e-14);
    }
}

#[test]
fn small_pulses_respect_multiaxis_cfl_and_requested_duration() {
    for dt in [0.2, 1.2] {
        let config = ScheduleConfig {
            dt,
            ..Default::default()
        };
        let mut a = Space::new(3).unwrap();
        let mut b = Space3::new(3).unwrap();
        a.alloc_rect(0, [0, 0], [0, 0]).unwrap();
        b.alloc_rect(0, [0, 0, 0], [0, 0, 0]).unwrap();
        a.set(Cell::new(1, 1), 1e-4);
        b.set(Cell3::new(1, 1, 1), 1e-4);
        let mut s = Schedule::with_buckets(config, 4);
        let mut t = Schedule3::with_buckets(config, 4);
        step_interval(&mut a, &mut s, &Advection::new([0.5, 0.5], 1.));
        step_interval3(&mut b, &mut t, &Advection3::new([0.25, 0.25, 0.5], 1.));
        for stats in [s.stats(), t.stats()] {
            assert_eq!(stats.all_finest_tile_steps, if dt == 0.2 { 8 } else { 16 });
            assert_eq!(stats.all_finest_tile_steps, stats.finest_equivalent_steps());
        }
        let expected = if dt == 0.2 {
            1e-4 * 0.2f64.powi(2)
        } else {
            1e-4 * 0.4f64.powi(16)
        };
        assert!((a.get(Cell::new(1, 1)).unwrap() - expected).abs() < 1e-16);
        assert!((b.get(Cell3::new(1, 1, 1)).unwrap() - expected).abs() < 1e-16);
        let mut mass = 0.;
        a.for_each_active_cell(|_, v| {
            assert!(v >= 0.);
            mass += v;
        });
        assert!((mass - 1e-4).abs() < 1e-16);
        mass = 0.;
        b.for_each_active_cell(|_, v| {
            assert!(v >= 0.);
            mass += v;
        });
        assert!((mass - 1e-4).abs() < 1e-16);
    }
}

#[test]
fn uniform_tiles_at_closed_walls_have_unbalanced_flux() {
    let config = ScheduleConfig {
        sleep_after: 1,
        ..Default::default()
    };
    let mut a = Space::new(3).unwrap();
    let mut b = Space3::new(3).unwrap();
    a.alloc_rect(0, [0, 0], [0, 0]).unwrap();
    b.alloc_rect(0, [0, 0, 0], [0, 0, 0]).unwrap();
    for x in 0..8 {
        for y in 0..8 {
            a.set(Cell::new(x, y), 1.);
            for z in 0..8 {
                b.set(Cell3::new(x, y, z), 1.);
            }
        }
    }
    let mut s = Schedule::new(config);
    let mut t = Schedule3::new(config);
    step_interval(&mut a, &mut s, &Advection::new([0., 1.], 1.));
    step_interval3(&mut b, &mut t, &Advection3::new([0., 0., -1.], 1.));
    assert!((a.get(Cell::new(4, 0)).unwrap() - 0.6).abs() < 1e-14);
    assert!((b.get(Cell3::new(4, 4, 7)).unwrap() - 0.6).abs() < 1e-14);
}
