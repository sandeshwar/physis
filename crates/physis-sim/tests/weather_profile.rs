use physis_sim::weather::{Atmosphere, Atmosphere3D, AtmosphereConfig};

const HEADER: &str = "height_m,temperature_K,humidity_fraction\n";

#[test]
fn pressure_integrates_every_segment_and_inversion() {
    let csv = format!("{HEADER}0,290,0.5\n250,290,0.7\n500,300,0.9\n1000,300,0.4");
    let a = Atmosphere3D::from_profile_csv(AtmosphereConfig::new(4), &csv).unwrap();
    let intervals = [
        125. / 290.,
        250. / 290. + (295_f64 / 290.).ln() / 0.04,
        250. / 290. + (300_f64 / 290.).ln() / 0.04 + 125. / 300.,
        250. / 290. + (300_f64 / 290.).ln() / 0.04 + 375. / 300.,
    ];
    for (k, integral) in intervals.into_iter().enumerate() {
        let temperature = [290., 295., 300., 300.][k];
        let humidity = [0.6, 0.8, 0.775, 0.525][k];
        let pressure = 101325. * (-9.80665 / 287.05 * integral).exp();
        assert!((a.hydrostatic_pressures()[k] - pressure).abs() < 1e-8);
        let tc: f64 = temperature - 273.15;
        let e = 611.2 * (17.67 * tc / (tc + 243.5)).exp();
        let q = humidity * 0.622 * e / (pressure - e);
        for air in &a.cells()[16 * k..16 * (k + 1)] {
            assert_eq!(air.temperature, temperature);
            assert!((air.vapor - q).abs() < 1e-14);
            assert_eq!(air.smoke, 0.);
        }
    }
}

#[test]
fn imported_saturation_persists_during_transport_with_ice_and_water() {
    for ice in [true, false] {
        let csv = format!("{HEADER}0,260,1\r\n1000,260,1\r\n");
        let mut cfg = AtmosphereConfig::new(8);
        cfg.ice = ice;
        cfg.mixing = 0.;
        let mut a = Atmosphere::from_profile_csv(cfg, &csv).unwrap();
        let initial = a.cells().to_vec();
        let water = a.water();
        a.step(3.).unwrap();
        for (before, after) in initial.iter().zip(a.cells()) {
            assert!((before.temperature - after.temperature).abs() < 1e-10);
            assert!((before.vapor - after.vapor).abs() < 1e-13);
        }
        assert!((water - a.water()).abs() < 1e-9);
    }
}

#[test]
fn malformed_and_incomplete_profiles_are_rejected() {
    let cfg = AtmosphereConfig::new(4);
    for bad in [
        "",
        "0,300,0.5",
        "10,300,0.5\n1000,300,0.5",
        "0,290,1\n999,290,1",
        "0,300,1\n500,300,1\n500,300,1\n1000,300,1",
        "0,300,1\n1000,300,1\n900,300,1",
        "0,NaN,0\n1000,290,1",
        "0,290,1\ninf,290,1",
        "0,300,1\n1000,300,1.1",
        "0,239,0\n1000,290,0",
        "0,300,0\n1000,300,1,2",
        "0,300,0\n1000,300",
    ] {
        assert!(
            Atmosphere::from_profile_csv(cfg, &format!("{HEADER}{bad}")).is_err(),
            "{bad}"
        );
    }
    assert!(
        Atmosphere::from_profile_csv(
            cfg,
            "height_ft,temperature_C,humidity_percent\n0,290,0\n1000,280,0"
        )
        .is_err()
    );
}
