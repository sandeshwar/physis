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
