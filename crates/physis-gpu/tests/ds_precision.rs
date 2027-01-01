//! Double-single precision tests.
//!
//! Every GPU test skips cleanly when no adapter exists, so a machine without a GPU stays
//! honest about what was actually checked.

use physis_gpu::{
    Boundary, Device, Ds, DsStencilSolver, Grid, StencilSolver, conserved_mass, cpu_reference_with,
    max_relative_error, max_relative_error_f64, probe_primitives, smooth_field,
};

fn device_or_skip(test: &str) -> Option<Device> {
    match Device::new() {
        Ok(device) => Some(device),
        Err(err) => {
            eprintln!("skipping {test}: no usable GPU adapter ({err})");
            None
        }
    }
}

fn pseudo_random(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

#[test]
fn wgsl_double_single_primitives_are_exact() {
    let Some(device) = device_or_skip("wgsl_double_single_primitives_are_exact") else {
        return;
    };
    let mut next = pseudo_random(0x5eed_5eed_1234_5678);
    let mut inputs: Vec<(f32, f32)> = (0..512)
        .map(|i| {
            let a = (next() * 2.0 - 1.0) as f32;
            let b = match i % 4 {
                0 => (next() * 2.0 - 1.0) as f32,
                1 => (next() * 2.0 - 1.0) as f32 * 1.0e-4,
                2 => (next() * 2.0 - 1.0) as f32 * 1.0e4,
                _ => -((f64::from(a)) * (1.0 + (next() - 0.5) * 1.0e-6)) as f32,
            };
            (a, b)
        })
        .collect();
    // `ds_quick_two_sum` is only exact for magnitude-ordered operands.
    let ordered: Vec<(f32, f32)> = (0..64)
        .map(|_| {
            let big = (next() * 2.0 - 1.0) as f32;
            let small = big * (next() * 1.0e-3) as f32;
            (big, small)
        })
        .collect();
    inputs.extend(ordered);

    let checks = probe_primitives(&device, &inputs).expect("probe primitives");
    assert_eq!(checks.len(), inputs.len());

    for (index, (&(a, b), check)) in inputs.iter().zip(&checks).enumerate() {
        let expected_sum = f64::from(a) + f64::from(b);
        let expected_prod = f64::from(a) * f64::from(b);
        assert_eq!(
            check.two_sum.to_f64(),
            expected_sum,
            "two_sum({a:e}, {b:e}) = {:?}",
            check.two_sum
        );
        assert_eq!(
            check.two_prod.to_f64(),
            expected_prod,
            "two_prod({a:e}, {b:e}) = {:?}",
            check.two_prod
        );
        assert_eq!(check.two_sum, Ds::two_sum(a, b));
        assert_eq!(check.two_prod, Ds::two_prod(a, b));
        assert_eq!(check.ds_add, Ds::from_f32(a) + Ds::from_f32(b));
        assert_eq!(check.ds_mul_f32, Ds::from_f32(a).mul_f32(b));
        if index >= 512 {
            assert_eq!(
                check.quick_two_sum.to_f64(),
                expected_sum,
                "quick_two_sum({a:e}, {b:e}) = {:?}",
                check.quick_two_sum
            );
        }
    }
}

#[test]
fn double_single_stencil_holds_1e_9_after_500_steps() {
    let Some(device) = device_or_skip("double_single_stencil_holds_1e_9_after_500_steps") else {
        return;
    };
    println!("adapter: {}", device.info());

    let grid = Grid::new(128, 128).expect("valid grid");
    let field = smooth_field(grid);
    let steps = 500;
    let reference = cpu_reference_with(&field, grid, steps, Boundary::Dirichlet);

    let mut ds = DsStencilSolver::new(&device, grid, Boundary::Dirichlet).expect("ds solver");
    ds.upload_f32(&field).expect("upload");
    ds.step(steps).expect("step");
    let paired = ds.read_f64().expect("read");
    let ds_error = max_relative_error_f64(&paired, &reference, grid);

    let mut plain = StencilSolver::new(&device, grid).expect("f32 solver");
    plain.upload(&field).expect("upload");
    plain.step(steps).expect("step");
    let f32_error = max_relative_error(&plain.read().expect("read"), &reference, grid);

    println!("double-single after {steps} steps: {ds_error:.3e}; plain f32: {f32_error:.3e}");
    assert!(
        ds_error < 1.0e-9,
        "double-single stencil drifted to {ds_error:.3e} after {steps} steps"
    );
    assert!(
        ds_error * 1.0e3 < f32_error,
        "double-single ({ds_error:.3e}) should beat plain f32 ({f32_error:.3e}) by far"
    );
}

#[test]
fn double_single_conservation_drift_under_1e_9_over_5000_steps() {
    let Some(device) =
        device_or_skip("double_single_conservation_drift_under_1e_9_over_5000_steps")
    else {
        return;
    };
    println!("adapter: {}", device.info());

    let grid = Grid::new(128, 128).expect("valid grid");
    let field = smooth_field(grid);

    let mut ds = DsStencilSolver::new(&device, grid, Boundary::Reflective).expect("ds solver");
    ds.upload_f32(&field).expect("upload");
    let report = ds.run_audited(5_000, 250).expect("audited run");

    println!(
        "double-single: {} steps, {} buckets, initial {:.9}, final {:.9}, drift {:.3e}",
        report.steps,
        report.buckets(),
        report.initial,
        report.final_total,
        report.relative_drift
    );
    assert_eq!(report.buckets(), 20);
    assert!(
        report.relative_drift < 1.0e-9,
        "conserved quantity drifted by {:.3e}",
        report.relative_drift
    );

    let mut plain =
        StencilSolver::with_boundary(&device, grid, Boundary::Reflective).expect("f32 solver");
    plain.upload(&field).expect("upload");
    let f32_report = plain.run_audited(5_000, 250).expect("audited run");
    println!(
        "plain f32 drift over the same run: {:.3e}",
        f32_report.relative_drift
    );
    assert!(
        f32_report.relative_drift > report.relative_drift,
        "the audit should see more drift on the f32 path ({:.3e}) than the pair ({:.3e})",
        f32_report.relative_drift,
        report.relative_drift
    );
}

#[test]
fn reflective_boundary_conserves_mass_in_the_f64_reference() {
    // No GPU needed: this checks the premise of the audit itself.
    let grid = Grid::new(48, 40).expect("valid grid");
    let field = smooth_field(grid);
    let initial = conserved_mass(
        &field.iter().map(|&v| f64::from(v)).collect::<Vec<f64>>(),
        grid,
    );
    let reference = cpu_reference_with(&field, grid, 400, Boundary::Reflective);
    let final_total = conserved_mass(&reference, grid);
    let drift = (final_total - initial).abs() / initial.abs();
    println!("f64 reference drift: {drift:.3e}");
    assert!(
        drift < 1.0e-13,
        "reflective f64 reference drifted by {drift:.3e}"
    );

    let dirichlet = cpu_reference_with(&field, grid, 400, Boundary::Dirichlet);
    let leaking = conserved_mass(&dirichlet, grid);
    assert!(
        (leaking - initial).abs() / initial.abs() > 1.0e-3,
        "a zero halo should leak mass, otherwise the audit proves nothing"
    );
}

#[test]
fn audit_rejects_a_zero_bucket() {
    let Some(device) = device_or_skip("audit_rejects_a_zero_bucket") else {
        return;
    };
    let grid = Grid::new(8, 8).expect("valid grid");
    let mut ds = DsStencilSolver::new(&device, grid, Boundary::Reflective).expect("ds solver");
    ds.upload_f32(&smooth_field(grid)).expect("upload");
    assert!(ds.run_audited(10, 0).is_err());
}

#[test]
fn double_single_upload_validates_length() {
    let Some(device) = device_or_skip("double_single_upload_validates_length") else {
        return;
    };
    let grid = Grid::new(16, 16).expect("valid grid");
    let mut ds = DsStencilSolver::new(&device, grid, Boundary::Dirichlet).expect("ds solver");
    assert!(ds.upload_f32(&[1.0, 2.0]).is_err());
    let widen = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<f64>>();
    assert!(ds.upload_f64(&widen(&smooth_field(grid))).is_ok());
}
