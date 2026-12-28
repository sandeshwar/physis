use physis_sim::weather::{Air, Atmosphere, Atmosphere3D, AtmosphereConfig};
#[test]
fn dry_transparent_column_cools_only_at_its_surface() {
    let mut cfg = AtmosphereConfig::new(8);
    cfg.mixing = 0.;
    cfg.sky_temperature = Some(255.);
    let mut air = Atmosphere::new(cfg, vec![Air::dry(290.); 64]).unwrap();
    let initial = air.moist_static_energy();
    let dt = 0.25;
    air.step(dt).unwrap();
    let expected = dt * 1000. * 5.670374419e-8 * (255_f64.powi(4) - 290_f64.powi(4));
    assert!((air.longwave_energy() - expected).abs() < 1e-8);
    assert!((air.moist_static_energy() - initial - expected).abs() < 1e-3);
    assert!(air.cells()[0].temperature < 290.);
    assert_eq!(air.cells()[8].temperature, 290.);
}

#[test]
fn isothermal_moist_equilibrium_and_thermal_budget() {
    let mut cfg = AtmosphereConfig::new(6);
    cfg.mixing = 0.;
    let mut cell = Air::dry(290.);
    cell.vapor = 0.005;
    cfg.sky_temperature = Some(290.);
    let mut air = Atmosphere3D::new(cfg, vec![cell; 216]).unwrap();
    air.step(2.).unwrap();
    assert!(air.longwave_energy().abs() < 1e-6);
    assert!(
        air.cells()
            .iter()
            .all(|c| (c.temperature - 290.).abs() < 1e-12)
    );
    cfg.sky_temperature = Some(250.);
    let mut air = Atmosphere3D::new(cfg, vec![cell; 216]).unwrap();
    let initial = air.moist_static_energy();
    air.step(5.).unwrap();
    assert!(air.cells()[215].temperature < 290.);
    assert!((air.moist_static_energy() - initial - air.longwave_energy()).abs() < 0.2);
    cfg.sky_temperature = Some(f64::NAN);
    assert!(Atmosphere3D::new(cfg, vec![cell; 216]).is_err());
}
