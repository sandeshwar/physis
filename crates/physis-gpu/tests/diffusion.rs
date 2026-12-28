use physis_gpu::{Device, DiffusionStepper, GpuError};

#[test]
fn diffusion_stages_validate_without_an_adapter() {
    let source = format!(
        "{}\n{}",
        physis_gpu::float_float::WGSL,
        include_str!("../src/diffusion.wgsl")
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 2);
}

#[test]
fn batched_diffusion_matches_a_discrete_mode_and_forcing() {
    let d = match Device::new() {
        Ok(d) => d,
        Err(GpuError::NoAdapter(_)) => return,
        Err(e) => panic!("{e}"),
    };
    for periodic in [false, true] {
        let n = 17;
        let k = std::f64::consts::PI * if periodic { 2. } else { 1. } / n as f64;
        let shape = [2, 3, n];
        let v: Vec<_> = (0..6 * n)
            .map(|i| (k * ((i / 6) as f64 + 0.5)).cos())
            .collect();
        let mut s = DiffusionStepper::new(&d, shape, periodic, &v, 0.1).unwrap();
        assert!(s.advance([0.9; 3], 0., 1).is_err());
        assert!(s.advance([f64::NAN, 0., 0.], 0., 1).is_err());
        assert!(s.advance([0.; 3], f64::INFINITY, 1).is_err());
        assert!(s.advance([0.; 3], 1e-80, 1).is_err());
        let mut decay = 1.;
        let mut shift = 0.;
        for (count, dt) in [(1, 0.2), (145, 0.1), (1, 0.03)] {
            s.advance([0.1, 0.1, dt], 0.0001, count).unwrap();
            let z = 4. * dt * (0.5 * k).sin().powi(2);
            decay *= (1. - z + 0.5 * z * z).powi(count as i32);
            shift += 0.0001 * f64::from(count);
            for (value, initial) in s.read().unwrap().iter().zip(&v) {
                assert!((value - (shift + decay * initial)).abs() < 1e-9);
            }
        }
    }
}

#[test]
fn component_bank_validates_rows_and_keeps_coupling_synchronous() {
    use physis_gpu::DiffusionRow;
    let d = match Device::new() {
        Ok(d) => d,
        Err(GpuError::NoAdapter(_)) => return,
        Err(e) => panic!("{e}"),
    };
    let shape = [3, 1, 1];
    assert!(DiffusionStepper::new_many(&d, shape, true, &[]).is_err());
    assert!(
        DiffusionStepper::new_many(&d, shape, true, &[(&[1.; 3], 0.), (&[1.; 4], 0.)]).is_err()
    );
    let mut s = DiffusionStepper::new_many(
        &d,
        shape,
        true,
        &[(&[10.; 3], 0.), (&[0.; 3], 0.), (&[1e-12; 3], 1e-12)],
    )
    .unwrap();
    let row = DiffusionRow {
        rates: [0.1, 0., 0.],
        source: 0.,
        reactions: &[(0, -1.), (1, 1.)],
    };
    let mut rows = [
        row,
        DiffusionRow {
            reactions: &[(0, 1.), (1, -1.)],
            ..row
        },
        DiffusionRow {
            reactions: &[],
            source: 1e-12,
            ..row
        },
    ];
    assert!(s.read().is_err());
    assert!(s.advance_many(&rows[..2], 0.01, 1).is_err());
    rows[0].reactions = &[(3, 0.)];
    assert!(s.advance_many(&rows, 0.01, 1).is_err());
    rows[0] = row;
    s.advance_many(&rows, 0.01, 140).unwrap();
    let gap = 5. * (1_f64 - 0.02 + 0.0002).powi(140);
    let values = s.read_many().unwrap();
    assert_eq!(values.len(), 3);
    for (field, expected, tolerance) in [
        (&values[0], 5. + gap, 1e-9),
        (&values[1], 5. - gap, 1e-9),
        (&values[2], 2.4e-12, 1e-22),
    ] {
        assert_eq!(field.len(), 3);
        assert!(field.iter().all(|v| (v - expected).abs() < tolerance));
    }
}
