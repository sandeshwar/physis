//! Fail closed on software adapters unless the operator explicitly opts in.
use physis_gpu::{Device, DiffusionStepper};
use std::{env, error::Error, f64::consts::TAU, time::Instant};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    let require_physical = match args.as_slice() {
        [] => true,
        [arg] if arg == "--allow-software" => false,
        _ => return Err("usage: validate_device [--allow-software]".into()),
    };
    let device = Device::new()?;
    eprintln!(
        "adapter: {} driver: {}",
        device.info(),
        device.info().driver
    );
    if require_physical
        && !matches!(
            device.info().device_type,
            wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
        )
    {
        return Err("physical GPU validation requires a discrete or integrated adapter".into());
    }
    let n = 40_usize;
    let k = TAU / n as f64;
    let wave: Vec<_> = (0..n * n * n)
        .map(|id| {
            [id % n, id / n % n, id / (n * n)]
                .map(|i| (i as f64 * k).cos())
                .iter()
                .product::<f64>()
        })
        .collect();
    let initial: Vec<_> = wave.iter().map(|v| 1. + v).collect();
    let mut solver = DiffusionStepper::new(&device, [n; 3], true, &initial, 0.)?;
    let steps = 128;
    let start = Instant::now();
    solver.advance([0.1; 3], 0., steps)?;
    let actual = solver.read()?;
    let seconds = start.elapsed().as_secs_f64();
    let z = 12. * 0.1 * (0.5 * k).sin().powi(2);
    let decay = (1. - z + 0.5 * z * z).powi(steps as i32);
    let mut error = 0_f64;
    let mut drift = 0.;
    for ((&value, &v), &x) in actual.iter().zip(&wave).zip(&initial) {
        if !value.is_finite() {
            return Err("non-finite device result".into());
        }
        error = error.max((value - (1. + v * decay)).abs());
        drift += value - x;
    }
    drift = (drift / initial.len() as f64).abs();
    if actual.len() != initial.len() || error > 1e-9 || drift > 1e-10 {
        return Err(format!("device verification failed: error {error:e}, drift {drift:e}").into());
    }
    println!("device_type,cells,steps,seconds_with_readback,max_error,mean_drift");
    println!(
        "{:?},{},{steps},{seconds:.6},{error:.5e},{drift:.5e}",
        device.info().device_type,
        actual.len()
    );
    Ok(())
}
