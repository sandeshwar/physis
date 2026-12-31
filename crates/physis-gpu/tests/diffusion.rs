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
    assert_eq!(module.entry_points.len(), 4);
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

#[test]
fn resident_region_preserves_holes_periodic_seams_and_forcing_across_batches() {
    use physis_gpu::DiffusionRow;
    let d = match Device::new() {
        Ok(d) => d,
        Err(GpuError::NoAdapter(_)) => return,
        Err(e) => panic!("{e}"),
    };
    let shape = [5, 7, 3];
    let n = shape.iter().product::<usize>();
    let mask = (0..n)
        .map(|i| i % 4 != 2 && i % 17 != 1)
        .collect::<Vec<_>>();
    let hot = (0..n)
        .map(|i| {
            if mask[i] {
                (i as f64 * 0.23).sin()
            } else {
                1e100
            }
        })
        .collect::<Vec<_>>();
    let cold = vec![0.; n];
    let fields = [(&hot[..], 1.), (&cold[..], 1.)];
    for invalid in [&mask[..n - 1], &vec![false; n]] {
        assert!(
            DiffusionStepper::new_many_with_mask(&d, shape, true, &fields, Some(invalid)).is_err()
        );
    }
    let rows = [
        DiffusionRow {
            rates: [0.1, 0.2, 0.3],
            source: 0.07,
            reactions: &[(0, -0.25), (1, 0.25)],
        },
        DiffusionRow {
            rates: [0.2, 0.12, 0.18],
            source: 0.,
            reactions: &[(0, 0.25), (1, -0.25)],
        },
    ];
    for periodic in [false, true] {
        let mut solver =
            DiffusionStepper::new_many_with_mask(&d, shape, periodic, &fields, Some(&mask))
                .unwrap();
        let mut reference = [hot.clone(), cold.clone()];
        for (x, &on) in reference[0].iter_mut().zip(&mask) {
            if !on {
                *x = 0.;
            }
        }
        let stage = |old: &[Vec<f64>; 2], dt: f64| {
            let mut out = old.clone();
            for (i, &on) in mask.iter().enumerate() {
                if !on {
                    continue;
                }
                for c in 0..2 {
                    let mut rate = rows[c].source + 0.25 * (old[1 - c][i] - old[c][i]);
                    let mut stride = 1;
                    for (axis, width) in shape.into_iter().enumerate() {
                        let coord = i / stride % width;
                        for dir in [-1, 1] {
                            let other = coord as isize + dir;
                            if !periodic && !(0..width as isize).contains(&other) {
                                continue;
                            }
                            let j = i - coord * stride
                                + other.rem_euclid(width as isize) as usize * stride;
                            if mask[j] {
                                rate += rows[c].rates[axis] * (old[c][j] - old[c][i]);
                            }
                        }
                        stride *= width;
                    }
                    out[c][i] += dt * rate;
                }
            }
            out
        };
        for (steps, dt) in [(129, 0.1), (2, 0.03)] {
            solver.advance_many(&rows, dt, steps).unwrap();
            for _ in 0..steps {
                let predicted = stage(&reference, dt);
                let twice = stage(&predicted, dt);
                for (x, y) in reference.iter_mut().flatten().zip(twice.iter().flatten()) {
                    *x = 0.5 * (*x + y);
                }
            }
            let actual = solver.read_many().unwrap();
            for (i, (&x, &y)) in actual
                .iter()
                .flatten()
                .zip(reference.iter().flatten())
                .enumerate()
            {
                assert!((x - y).abs() < 1e-9, "field index {i}: {x} vs {y}");
                if !mask[i % n] {
                    assert_eq!(x, 0.);
                }
            }
        }
    }
}

/// Two fields that turn into each other keep their amplitude. Two stages would
/// amplify it by a factor of 1.13 here.
#[test]
fn three_stages_do_not_amplify_an_oscillation() {
    use physis_gpu::DiffusionRow;
    let d = match Device::new() {
        Ok(d) => d,
        Err(GpuError::NoAdapter(_)) => return,
        Err(e) => panic!("{e}"),
    };
    let ones = [1.; 8];
    let zeros = [0.; 8];
    let mut solver = DiffusionStepper::new_many(&d, [4, 2, 1], true, &[(&ones, 0.), (&zeros, 1.)])
        .unwrap()
        .with_three_stages()
        .unwrap();
    let row = |reactions| DiffusionRow {
        rates: [0.1, 0.1, 0.],
        source: 0.,
        reactions,
    };
    let (step, steps) = (0.1, 10_000);
    solver
        .advance_many(&[row(&[(1, 1.)]), row(&[(0, -1.)])], step, steps)
        .unwrap();
    // The growth factor of the method for a rate i.
    let (real, imaginary) = (1. - step * step / 2., step - step.powi(3) / 6.);
    let growth = real.hypot(imaginary).powi(steps as i32);
    let phase = f64::from(steps) * imaginary.atan2(real);
    let values = solver.read_many().unwrap();
    for (field, exact) in [(&values[0], phase.cos()), (&values[1], -phase.sin())] {
        for value in field {
            assert!((value - growth * exact).abs() < 1e-8, "{value} {exact}");
        }
    }
    assert!(growth < 1.);
}
