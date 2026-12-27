//! Four time-step buckets on a cubic brick decomposition: every bucket is
//! actually used, the work saved against an all-finest run is reported, and
//! the conserved totals do not move.

use physis_discir::tiled3d::TiledDomain3D;
use physis_discir::*;
use physis_space::schedule::ScheduleConfig;

const NX: usize = 64;
const NY: usize = 16;
const NZ: usize = 16;

#[test]
fn four_buckets_are_used_and_saved_work_is_reported() {
    let grid = Grid3D::new(0.0, 0.0, 0.0, 1.0, 1.0, 1.0, NX, NY, NZ).unwrap();
    // One brick per amplitude: a triangle inside each brick keeps the peak
    // gradient equal to the brick's amplitude and returns to zero at the
    // shared faces, so the four buckets are populated deterministically.
    let amplitudes = [0.2, 0.04, 0.02, 0.006];
    let mut field = Scalar3D::from_fn(grid.clone(), Location3D::Cell, |x, _, _| {
        let cell = (x * NX as f64).floor() as usize;
        let local = cell % 16;
        amplitudes[(cell / 16).min(3)] * local.min(15 - local) as f64
    });
    field.set_bounds(Bounds3D::periodic());
    let model = AdvectionDiffusion3D::uniform(&grid, [0.05, 0.0, 0.0], 0.0)
        .with_scheme(AdvectionScheme::Upwind)
        .with_bounds(Bounds3D::periodic());
    let config = ScheduleConfig {
        dt: 0.01,
        fine_activity: 0.1,
        sleep_activity: 0.0,
        sleep_after: 3,
        wake_flux: 0.0,
    };
    let mut domain = TiledDomain3D::from_field(&field, [4, 1, 1], model)
        .unwrap()
        .with_buckets(config, 4);
    let report = domain.run(1);
    println!("{report}");

    assert_eq!(report.bucket_levels, 4);
    assert_eq!(report.work.bucket_steps, [8, 4, 2, 1]);
    assert_eq!(report.awake_brick_steps(), 15);
    assert_eq!(report.level_distribution(), [0.25, 0.75, 0.]);
    assert_eq!(
        report.work.tiles_per_bucket(),
        &[1, 1, 1, 1],
        "the four bricks should land one per bucket"
    );
    assert!(
        report.work.bucket_steps.iter().all(|&steps| steps > 0),
        "not every bucket ran: {:?}",
        report.work.bucket_steps
    );
    assert_eq!(report.work.active_buckets(), 4);
    assert!(report.saved_tile_steps() > 0);
    assert!(
        report.saved_fraction() > 0.5,
        "bucketing saved only {:.3} of the all-finest steps",
        report.saved_fraction()
    );
    let distribution = report.bucket_distribution();
    assert_eq!(distribution.len(), 4);
    for share in &distribution {
        assert!((share - 0.25).abs() < 1e-12, "bucket share {share}");
    }
    assert!((distribution.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(
        report.scalar_drift_relative() < 1e-12,
        "mass drift {:e}",
        report.scalar_drift_relative()
    );
    assert!(
        report.energy_drift_relative() < 1e-12,
        "energy drift {:e}",
        report.energy_drift_relative()
    );
}
