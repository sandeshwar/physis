use physis_sim::weather::{Air, Atmosphere, Atmosphere3D, AtmosphereConfig};

#[test]
fn solar_heating_matches_incident_flux_and_albedo() {
    let mut cfg = AtmosphereConfig::new(6);
    cfg.sunlight = 500.;
    cfg.albedo = 0.25;
    cfg.mixing = 0.;
    let mut air = Atmosphere3D::new(cfg, vec![Air::dry(295.); 216]).unwrap();
    let initial = air.moist_static_energy();
    air.step(2.).unwrap();
    assert!((air.solar_energy() - 7.5e8).abs() < 1e-5);
    assert!((air.reflected_energy() - 2.5e8).abs() < 1e-5);
    assert!((air.moist_static_energy() - initial - air.solar_energy()).abs() < 0.2);
    assert!(air.cells()[0].temperature > 295.);
    assert_eq!(air.cells()[36].temperature, 295.);
}
#[test]
fn a_cloud_shades_the_ground_and_closes_the_column_budget() {
    let mut cfg = AtmosphereConfig::new(6);
    cfg.sunlight = 500.;
    cfg.albedo = 0.;
    cfg.mixing = 0.;
    let mut cells = vec![Air::dry(295.); 36];
    for a in &mut cells[30..] {
        a.cloud = 0.001;
    }
    let mut air = Atmosphere::new(cfg, cells).unwrap();
    let initial = air.moist_static_energy();
    air.step(0.1).unwrap();
    assert!((air.cells()[0].temperature - 295.).abs() < 1e-10);
    assert!((air.solar_energy() + air.reflected_energy() - 50000.).abs() < 1e-7);
    assert!((air.moist_static_energy() - initial - air.solar_energy()).abs() < 0.01);
}
