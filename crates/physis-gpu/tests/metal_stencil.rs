use physis_gpu::{Device, Grid, StencilSolver, cpu_reference, max_relative_error, smooth_field};

fn device_or_skip(test: &str) -> Option<Device> {
    match Device::new() {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("skipping {test}: no usable GPU adapter ({err})");
            None
        }
    }
}

#[test]
fn reports_selected_adapter() {
    let Some(device) = device_or_skip("reports_selected_adapter") else {
        return;
    };
    let info = device.info();
    println!("adapter: {} | backend: {}", info.name, info.backend);
    assert!(
        !info.name.trim().is_empty(),
        "adapter name must not be empty"
    );

    if cfg!(target_os = "macos") {
        assert_eq!(
            info.backend,
            wgpu::Backend::Metal,
            "macOS must select the Metal backend, got {info}"
        );
        assert!(
            info.name.to_lowercase().contains("apple")
                || info.name.to_lowercase().contains("m1")
                || info.name.to_lowercase().contains("m2")
                || info.name.to_lowercase().contains("m3")
                || info.name.to_lowercase().contains("m4"),
            "expected an Apple Metal adapter by name, got {info}"
        );
    }
}

#[test]
fn gpu_matches_cpu_f64_reference_after_50_steps() {
    let Some(device) = device_or_skip("gpu_matches_cpu_f64_reference_after_50_steps") else {
        return;
    };
    println!(
        "adapter: {} | backend: {}",
        device.info().name,
        device.info().backend
    );

    let grid = Grid::new(128, 128).expect("valid grid");
    let field = smooth_field(grid);
    let reference = cpu_reference(&field, grid, 50);

    let mut solver = StencilSolver::new(&device, grid).expect("create stencil solver");
    solver.upload(&field).expect("upload field");
    solver.step(50).expect("dispatch stencil");
    let gpu = solver.read().expect("read back field");

    let relative = max_relative_error(&gpu, &reference, grid);
    println!("max relative error after 50 steps: {relative:.3e}");
    assert!(
        relative < 1.0e-5,
        "GPU and f64 CPU reference diverged: max relative error {relative:.3e}"
    );
}

#[test]
fn cpu_reference_keeps_halo_at_zero() {
    let grid = Grid::new(16, 16).expect("valid grid");
    let field = smooth_field(grid);
    let reference = cpu_reference(&field, grid, 10);
    for y in 0..grid.height() + 2 {
        for x in 0..grid.width() + 2 {
            let interior = x > 0 && y > 0 && x <= grid.width() && y <= grid.height();
            if !interior {
                assert_eq!(reference[(y * grid.stride() + x) as usize], 0.0);
            }
        }
    }
}

#[test]
fn f32_reflective_halo_matches_the_f64_reference() {
    let Some(device) = device_or_skip("f32_reflective_halo_matches_the_f64_reference") else {
        return;
    };
    use physis_gpu::{Boundary, cpu_reference_with};

    let grid = Grid::new(64, 64).expect("valid grid");
    let field = smooth_field(grid);
    let boundary = Boundary::Reflective;
    let reference = cpu_reference_with(&field, grid, 40, boundary);

    let mut solver =
        StencilSolver::with_boundary(&device, grid, boundary).expect("create reflective solver");
    solver.upload(&field).expect("upload field");
    solver.step(40).expect("dispatch stencil");
    let gpu = solver.read().expect("read back field");

    let relative = max_relative_error(&gpu, &reference, grid);
    println!("reflective f32 max relative error after 40 steps: {relative:.3e}");
    assert!(
        relative < 1.0e-5,
        "reflective f32 path diverged: {relative:.3e}"
    );
}
