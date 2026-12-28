use physis_sim::weather::{Air, Atmosphere, Atmosphere3D, AtmosphereConfig, Frozen};

fn cold() -> AtmosphereConfig {
    let mut cfg = AtmosphereConfig::new(4);
    cfg.ice = true;
    cfg.temperature = 265.;
    cfg.mixing = 0.;
    cfg.snow_speed = 0.;
    cfg.fall_speed = 0.;
    cfg
}

#[test]
fn freezing_releases_fusion_heat_and_melting_absorbs_it() {
    let cfg = cold();
    for (temp, freeze) in [(265., true), (290., false)] {
        let load = 0.001;
        let mut cell = Air::dry(temp);
        if freeze {
            cell.rain = load;
        }
        let ice = Frozen {
            ice: 0.,
            snow: if freeze { 0. } else { load },
        };
        let mut a = Atmosphere::new(cfg, vec![cell; 16])
            .unwrap()
            .with_frozen(vec![ice; 16])
            .unwrap();
        let energy = a.moist_static_energy();
        a.step(1.).unwrap();
        let delta = if freeze { 334. / 1004. } else { -334. / 1004. };
        assert!((a.cells()[0].temperature - temp - delta).abs() < 1e-10);
        assert_eq!(a.frozen().unwrap()[0].snow, cell.rain);
        assert_eq!(a.cells()[0].rain, ice.snow);
        assert!((a.moist_static_energy() - energy).abs() < 0.001);
    }
}

#[test]
fn partial_freezing_leaves_both_phases_at_the_melting_point() {
    let cell = Air {
        rain: 0.002,
        ..Air::dry(273.15 - 334. / 1004.)
    };
    let mut a = Atmosphere::new(cold(), vec![cell; 16]).unwrap();
    a.step(2.).unwrap();
    assert_eq!(a.cells()[0].temperature, 273.15);
    assert!((a.frozen().unwrap()[0].snow - 0.001).abs() < 1e-14);
    assert!((a.cells()[0].rain - 0.001).abs() < 1e-14);
}

#[test]
fn snow_sublimates_and_cools_by_the_sum_of_both_latent_heats() {
    let mut cfg = cold();
    cfg.rain_evaporation = 1.;
    let mut a = Atmosphere::new(cfg, vec![Air::dry(265.); 16])
        .unwrap()
        .with_frozen(vec![
            Frozen {
                ice: 0.,
                snow: 0.001
            };
            16
        ])
        .unwrap();
    a.step(1.).unwrap();
    let vapor = 0.001 * (1. - (-1_f64).exp());
    assert!((a.cells()[0].vapor - vapor).abs() < 1e-12);
    assert!((a.cells()[0].temperature - 265. + 2.834e6 * vapor / 1004.).abs() < 1e-10);
}

#[test]
fn homogeneous_snow_settles_at_the_specified_speed_and_closes_both_budgets() {
    let mut cfg = cold();
    cfg.snow_speed = 1.5;
    let mut a = Atmosphere3D::new(cfg, vec![Air::dry(265.); 64])
        .unwrap()
        .with_frozen(vec![
            Frozen {
                ice: 0.,
                snow: 0.001
            };
            64
        ])
        .unwrap();
    let energy = a.moist_static_energy();
    let water = a.water();
    a.step(1.).unwrap();
    let expected = 1.5 * 1e6 * 1.2 * 0.001;
    assert!((a.snow_fallout() - expected).abs() < 1e-9);
    assert_eq!(a.snow_fallout(), a.fallout());
    assert!((a.water() + a.fallout() - water).abs() < 1e-8);
    assert!((a.moist_static_energy() - energy).abs() < 1.);
}

#[test]
fn rising_air_forms_ice_and_snow_in_sunlight() {
    let mut cfg = cold();
    cfg.n = 12;
    cfg.snow_speed = 1.;
    cfg.humidity = 1.;
    cfg.temperature = 270.;
    cfg.sunlight = 400.;
    cfg.albedo = 0.65;
    cfg.wind = 1.;
    cfg.cloud_threshold = 0.00001;
    cfg.mixing = 2.;
    cfg.mixing_length = 5.;
    let mut air = Atmosphere::plume_with(cfg, false).unwrap();
    let water = air.water();
    let energy = air.moist_static_energy();
    air.step(120.).unwrap();
    assert!(
        air.frozen()
            .unwrap()
            .iter()
            .any(|s| s.ice > 0. && s.snow > 0.)
    );
    assert!((air.water() + air.fallout() - water).abs() < 1e-7);
    assert!((air.moist_static_energy() - energy - air.solar_energy()).abs() < 0.1);
    assert!((air.solar_energy() + air.reflected_energy() - 400. * 120. * cfg.side).abs() < 1e-5);
}

#[test]
fn cold_fields_and_inputs_are_validated() {
    let air = Atmosphere::plume(4).unwrap();
    assert!(air.frozen().is_none());
    assert!(air.with_frozen(vec![Frozen::default(); 16]).is_err());
    let air = Atmosphere::plume_with(cold(), false).unwrap();
    assert!(air.clone().with_frozen(vec![]).is_err());
    assert!(
        air.with_frozen(vec![Frozen { ice: 0., snow: -1. }; 16])
            .is_err()
    );
    let mut cfg = cold();
    cfg.snow_speed = -1.;
    assert!(Atmosphere::plume_with(cfg, false).is_err());
    cfg.snow_speed = 1.;
    cfg.temperature = 250.;
    assert!(Atmosphere::plume_with(cfg, false).is_err());
}
