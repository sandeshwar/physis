use physis_sim::shallow::{Basin, Column};

#[test]
fn lake_at_rest_preserves_dry_islands_and_wet_cells() {
    let mut lake = Basin::from_fn([48, 24], [5., 2.5], |[x, y]| {
        let bed = (x.sin() + y.cos()).abs();
        Column {
            bed,
            depth: (1. - bed).max(0.),
            velocity: [0.; 2],
        }
    })
    .unwrap();
    let initial: Vec<_> = lake.columns().collect();
    let volume = lake.volume();
    lake.step(0.3).unwrap();
    for (a, b) in lake.columns().zip(initial) {
        assert!((a.depth - b.depth).abs() < 1e-13);
        assert!(a.velocity.iter().all(|u| u.abs() < 1e-11));
    }
    assert!((volume - lake.volume()).abs() < 1e-13);
}

// Ritter's exact centred rarefaction between a reservoir and a dry bed.
// Stop before the first reflection at either end.
fn ritter(n: usize) -> f64 {
    let mut lake = Basin::from_fn([n, 1], [10., 1.], |[x, _]| Column {
        depth: if x < 5. { 1. } else { 0. },
        ..Default::default()
    })
    .unwrap();
    let t = 0.6;
    let c = 9.80665_f64.sqrt();
    lake.step(t).unwrap();
    assert!((lake.volume() - 5.).abs() < 5e-14);
    lake.columns()
        .enumerate()
        .map(|(i, q)| {
            assert!(q.depth >= 0.);
            let x = (i as f64 + 0.5) * 10. / n as f64 - 5.;
            let h = ((2. - x / (t * c)) / 3.).clamp(0., 1.).powi(2);
            (q.depth - h).abs()
        })
        .sum::<f64>()
        / n as f64
}

#[test]
fn advancing_shoreline_converges_to_ritter() {
    let errors = [80, 160, 320].map(ritter);
    eprintln!("Ritter mean absolute depth errors (m): {errors:?}");
    assert!(errors[2] < 0.012);
    assert!(errors.windows(2).all(|w| w[1] < 0.8 * w[0]));
}

#[test]
fn flood_across_a_step_is_symmetric_and_conservative() {
    let mut pool = Basin::from_fn([36, 36], [4.; 2], |[x, y]| Column {
        depth: if x + y < 2.5 { 0.7 } else { 0. },
        bed: if x.max(y) > 2.6 { 0.2 } else { 0. },
        velocity: [0.; 2],
    })
    .unwrap();
    let v = pool.volume();
    pool.step(0.5).unwrap();
    let cols: Vec<_> = pool.columns().collect();
    assert!(cols.iter().any(|c| c.bed > 0. && c.depth > 0.01));
    for i in 0..cols.len() {
        let mirror = cols[(i % 36) * 36 + i / 36];
        assert!((cols[i].depth - mirror.depth).abs() < 1e-12);
        assert!(
            (cols[i].velocity[0] * cols[i].depth - mirror.velocity[1] * mirror.depth).abs() < 1e-12
        );
    }
    assert!((pool.volume() - v).abs() < 1e-13);
}

#[test]
fn dry_domain_and_invalid_inputs() {
    let mut dry = Basin::from_fn([5, 9], [2., 2.], |_| Column::default()).unwrap();
    assert_eq!(dry.step(1.).unwrap(), 1);
    assert_eq!(dry.volume(), 0.);
    assert!(dry.step(f64::NAN).is_err());
    assert_eq!(dry.time(), 1.);
    assert!(Basin::from_fn([usize::MAX, 2], [1.; 2], |_| Column::default()).is_err());
    assert!(
        Basin::from_fn([2; 2], [1.; 2], |_| Column {
            depth: -1.,
            ..Default::default()
        })
        .is_err()
    );
}
