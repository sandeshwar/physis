use physis_sim::electrothermal::{Conductor, Material};

fn metal() -> Material {
    Material {
        conductivity: 1000.,
        coefficient: 0.004,
        reference: 300.,
        thermal: 10.,
        capacity: 2e6,
    }
}

fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} != {b} within {tol}");
}

#[test]
fn homogeneous_box_matches_integrated_temperature_and_current() {
    for shape in [[1, 1, 1], [16, 16, 1], [8, 9, 10]] {
        let mut solid = Conductor::new(shape, [0.01; 3], 1., |_| (metal(), 300.)).unwrap();
        near(solid.current(), 10., 1e-12);
        near(solid.power(), 10., 1e-12);
        for (i, &v) in solid.potentials().iter().enumerate() {
            near(
                v,
                1. - (i % shape[0]) as f64 / shape[0] as f64 - 0.5 / shape[0] as f64,
                1e-12,
            );
        }
        solid.step(2.).unwrap();
        // dθ/dt = 5 / (1 + 0.004 θ), with θ = T - 300.
        let rise = 20. / (1. + 1.08_f64.sqrt());
        for &t in solid.temperatures() {
            near(t, 300. + rise, 3e-5);
        }
        near(solid.current(), 10. / 1.08_f64.sqrt(), 2e-6);
        near(solid.heat(), 2. * rise, 6e-5);
        near(solid.energy_change(), solid.heat(), 1e-9);
        assert_eq!(solid.time(), 2.);
    }
}

#[test]
fn series_resistance_deposits_more_heat_in_the_resistive_layer() {
    let solid = Conductor::new([2, 3, 4], [2., 3., 4.], -3., |[x, _, _]| {
        let m = Material {
            conductivity: if x == 0 { 1. } else { 0.5 },
            ..metal()
        };
        (m, 300.)
    })
    .unwrap();
    near(solid.current(), -12., 1e-11);
    near(solid.power(), 36., 1e-11);
    for pair in solid.heating().chunks_exact(2) {
        near(pair[0], 1., 1e-11);
        near(pair[1], 2., 1e-11);
    }
    near(solid.potentials()[0], -2.5, 1e-12);
    near(solid.potentials()[1], -1., 1e-12);
}

#[test]
fn transverse_paths_add_currents_and_react_to_their_own_temperature() {
    let mut solid = Conductor::new([10, 2, 1], [1., 2., 1.], 1., |[_, y, _]| {
        let m = Material {
            conductivity: if y == 0 { 1. } else { 3. },
            thermal: 0.,
            capacity: 1.,
            ..metal()
        };
        (m, 300.)
    })
    .unwrap();
    near(solid.current(), 4., 1e-10);
    solid.step(1.).unwrap();
    for (i, &t) in solid.temperatures().iter().enumerate() {
        let rate: f64 = if i < 10 { 1. } else { 3. };
        near(
            t,
            300. + 2. * rate / (1. + (1. + 0.008 * rate).sqrt()),
            5e-6,
        );
    }
    near(
        solid.current(),
        1. / 1.008_f64.sqrt() + 3. / 1.024_f64.sqrt(),
        5e-7,
    );
    near(solid.energy_change(), solid.heat(), 1e-10);
}

#[test]
fn zero_voltage_conduction_conserves_energy_and_lowers_the_peak() {
    let mut sample = Conductor::new([4, 7, 5], [0.01; 3], 0., |[x, y, z]| {
        let t = if [x, y, z] == [1, 2, 3] { 380. } else { 300. };
        (metal(), t)
    })
    .unwrap();
    assert!(sample.step(1.).unwrap() > 1);
    assert_eq!(sample.current(), 0.);
    assert_eq!(sample.heat(), 0.);
    near(sample.energy_change(), 0., 1e-10);
    assert!(
        sample
            .temperatures()
            .iter()
            .all(|&t| (300.0..380.).contains(&t))
    );
}

#[test]
fn hot_region_redistributes_current_in_a_three_dimensional_box() {
    let shape = [7, 8, 9];
    let mut solid = Conductor::new(shape, [0.01; 3], 1., |[x, y, z]| {
        let t = if x < 4 && y < 4 && z < 5 { 430. } else { 300. };
        (metal(), t)
    })
    .unwrap();
    let start = solid.current();
    assert!((7.0..10.).contains(&start));
    // Potential is nonuniform on planes normal to the applied field.
    assert!((solid.potentials()[3] - solid.potentials()[3 + 7 * 6]).abs() > 0.01);
    let output = solid.heating().iter().sum::<f64>() * 1e-6 / 504.;
    near(output, solid.power(), 1e-8);
    solid.step(0.15).unwrap();
    let evolved = solid.current();
    assert!((start - evolved).abs() > 1e-4);
    near(solid.energy_change(), solid.heat(), 1e-8);
    let mut reversed = Conductor::new(shape, [0.01; 3], -1., |[x, y, z]| {
        let t = if x < 4 && y < 4 && z < 5 { 430. } else { 300. };
        (metal(), t)
    })
    .unwrap();
    reversed.step(0.15).unwrap();
    near(evolved, -reversed.current(), 1e-10);
    assert_eq!(solid.temperatures(), reversed.temperatures());
}

#[test]
fn invalid_material_or_runaway_does_not_produce_partial_results() {
    for shape in [[usize::MAX, 2, 2], [0, 4, 1], [1, 1, 1_048_577]] {
        assert!(Conductor::new(shape, [1.; 3], 0., |_| unreachable!()).is_err());
    }
    for m in [
        Material {
            thermal: -1.,
            ..metal()
        },
        Material {
            coefficient: f64::NAN,
            ..metal()
        },
        Material {
            capacity: 0.,
            ..metal()
        },
        Material {
            conductivity: 0.,
            ..metal()
        },
    ] {
        assert!(Conductor::new([1; 3], [1.; 3], 1., |_| (m, 300.)).is_err());
    }
    let m = Material {
        coefficient: -0.1,
        ..metal()
    };
    let mut solid = Conductor::new([2, 2, 1], [0.01; 3], 1., |_| (m, 300.)).unwrap();
    for dt in [0., -1., f64::NAN, f64::INFINITY, 2.] {
        assert!(solid.step(dt).is_err());
        assert_eq!(solid.time(), 0.);
        assert_eq!(solid.heat(), 0.);
        assert_eq!(solid.temperatures(), &[300.; 4]);
    }
    solid.step(0.1).unwrap();
    assert!(solid.current() > 10.);
}

#[test]
fn uniform_time_step_is_exact_for_strong_temperature_feedback() {
    let m = Material {
        coefficient: 0.15,
        ..metal()
    };
    let mut sample = Conductor::new([24; 3], [0.01; 3], 1., |_| (m, 300.)).unwrap();
    assert_eq!(sample.step(2.).unwrap(), 1);
    near(sample.temperatures()[0], 300. + 1. / 0.15, 1e-12);
    near(sample.current(), 5., 1e-12);
    near(sample.heat(), 2. / 0.15, 1e-11);
    near(sample.energy_change(), sample.heat(), 1e-10);
}
