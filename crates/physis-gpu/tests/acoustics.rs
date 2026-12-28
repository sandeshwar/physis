#[test]
fn acoustic_kernel_validates_without_an_adapter() {
    let source = format!(
        "{}\n{}",
        physis_gpu::float_float::WGSL,
        include_str!("../src/acoustics.wgsl")
    );
    let module = naga::front::wgsl::parse_str(&source).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap();
    assert_eq!(module.entry_points.len(), 1);
}

#[test]
fn batched_pressure_mode_matches_discrete_solution() {
    use physis_gpu::{Device, GpuError, WaveStepper};
    let d = match Device::new() {
        Ok(d) => d,
        Err(GpuError::NoAdapter(_)) => return,
        Err(e) => panic!("{e}"),
    };
    let n = 33;
    let k = std::f64::consts::PI / n as f64;
    let angle = 2. * (0.5 * (k / 2.).sin()).asin();
    let x: Vec<_> = (0..n).map(|i| ((i as f64 + 0.5) * k).cos()).collect();
    let prev: Vec<_> = x.iter().map(|q| q * angle.cos()).collect();
    let mut s = WaveStepper::new(&d, [n, 1, 1], [&x, &prev], &vec![true; n], 0.5, true).unwrap();
    let mut total = 0;
    for steps in [1, 4, 257] {
        s.advance(steps).unwrap();
        total += steps;
        for (actual, initial) in s.read().unwrap().iter().zip(&x) {
            assert!((actual - initial * (angle * total as f64).cos()).abs() < 1e-9);
        }
    }
}
