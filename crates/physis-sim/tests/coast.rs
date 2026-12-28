use physis_sim::coast::Run;

#[test]
fn seismic_and_weather_forcing_change_coupled_scene() {
    let mut frames = 0;
    let mut last = 0.;
    let active = Run {
        seconds: 3,
        ..Run::default()
    }
    .simulate(|s| {
        frames += 1;
        assert_eq!(s.rocks.len(), 12);
        assert_eq!(s.fish.len(), 48);
        assert!(s.time >= last);
        assert!((s.time - s.air.time()).abs() < 1e-9);
        assert!((s.time - s.orbits.time()).abs() < 1e-9);
        last = s.time;
        Ok(())
    })
    .unwrap();
    let calm = Run {
        seconds: 3,
        wind: 0.,
        peak_acceleration: 0.,
    }
    .simulate(|_| Ok(()))
    .unwrap();
    assert_eq!(frames, 31);
    assert_eq!(last, 3.);
    assert_eq!(calm.peak_roof_motion, 0.);
    assert!(active.peak_roof_motion > 0.001);
    assert!(active.peak_tree_motion > calm.peak_tree_motion + 0.01);
    assert!(active.contacts > 0 && active.max_rock_travel > 1.);
    assert!(active.min_clearance > 100.);
    assert!((9.7..9.9).contains(&active.gravity));
    assert!((1300.0..1450.).contains(&active.incident_flux));
    assert!(active.final_cloud_kg > 0.);
    assert!(active.relative_water_error < 1e-10);
}

#[test]
fn input_and_export_errors_stop_the_run() {
    for c in [
        Run {
            wind: f64::NAN,
            ..Run::default()
        },
        Run {
            seconds: 0,
            ..Run::default()
        },
        Run {
            peak_acceleration: -1.,
            ..Run::default()
        },
    ] {
        assert!(
            c.simulate(|_| panic!("invalid scenario reached observer"))
                .is_err()
        );
    }
    assert_eq!(
        Run::default()
            .simulate(|_| Err("sink failed".into()))
            .unwrap_err(),
        "sink failed"
    );
}
