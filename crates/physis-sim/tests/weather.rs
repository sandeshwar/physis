//! Independent budget and microphysics checks for the moist-air slice.
use physis_sim::weather::{Air, Atmosphere, AtmosphereConfig};

fn column() -> AtmosphereConfig {
    let mut cfg = AtmosphereConfig::new(4);
    cfg.side = 100.0;
    cfg.mixing = 0.0;
    cfg.cloud_threshold = 0.1;
    cfg
}

fn enthalpy(cell: &Air) -> f64 {
    1004.0 * cell.temperature + 2.5e6 * cell.vapor
}

#[test]
fn supersaturation_warms_air_to_liquid_water_equilibrium() {
    let cfg = column();
    let air = Air {
        vapor: 0.013,
        ..Air::dry(283.15)
    };
    let mut sky = Atmosphere::new(cfg, vec![air; 16]).unwrap();
    let start = sky.water();
    sky.step(1.0).unwrap();
    let c = sky.cells()[0];
    assert!(c.temperature > air.temperature && c.cloud > 0.0);
    assert!((sky.water() - start).abs() < 1e-11);
    assert!((enthalpy(&c) - enthalpy(&air)).abs() < 1e-8);
    // Independent check against the Tetens saturation fit at the bottom
    // cell centre. Agreement within 0.5% in this temperature range.
    let tc = c.temperature - 273.15;
    let es = 610.78 * 10_f64.powf(7.5 * tc / (tc + 237.3));
    let pressure = 101325.0 - 1.2 * 9.81 * 12.5;
    let expected = 0.622 * es / (pressure - es);
    assert!((c.vapor / expected - 1.0).abs() < 0.005);
    assert_eq!(sky.flow().velocity().max_speed(), 0.0);
}

#[test]
fn dry_air_evaporates_cloud_and_cools_by_latent_heat() {
    let initial = Air {
        cloud: 0.001,
        ..Air::dry(300.0)
    };
    let mut sky = Atmosphere::new(column(), vec![initial; 16]).unwrap();
    sky.step(1.0).unwrap();
    for cell in sky.cells() {
        assert_eq!(cell.cloud, 0.0);
        assert_eq!(cell.vapor, initial.cloud);
        assert!((cell.temperature - (300.0 - 2500.0 / 1004.0)).abs() < 1e-12);
    }
}

#[test]
fn settling_flux_matches_terminal_speed_and_closes_the_water_budget() {
    let cfg = column();
    let water = Air {
        rain: 0.001,
        ..Air::dry(290.0)
    };
    let mut sky = Atmosphere::new(cfg, vec![water; 16]).unwrap();
    let start = sky.water();
    sky.step(1.0).unwrap();
    let expected = cfg.side * 1.2 * water.rain * cfg.fall_speed;
    assert!((sky.fallout() - expected).abs() < 1e-12);
    sky.step(80.0).unwrap();
    assert!(sky.fallout() > 0.99 * start);
    assert!((sky.water() + sky.fallout() - start).abs() < 1e-11);
    assert!(sky.cells().iter().all(|a| a.rain >= 0.0));
}

#[test]
fn buoyant_plume_rises_condenses_and_rains_without_creating_smoke_or_water() {
    let n = 16;
    let mut sky = Atmosphere::plume(n).unwrap();
    let smoke = |s: &Atmosphere| s.cells().iter().map(|a| a.smoke).sum::<f64>();
    let mean_height = |s: &Atmosphere| {
        s.cells()
            .iter()
            .enumerate()
            .map(|(i, a)| a.smoke * (i / n) as f64)
            .sum::<f64>()
            / smoke(s)
    };
    let static_energy = |s: &Atmosphere| {
        s.cells()
            .iter()
            .enumerate()
            .map(|(i, a)| enthalpy(a) + 9.81 * 1000.0 * (i / n) as f64 / n as f64)
            .sum::<f64>()
    };
    let water = sky.water();
    let z = mean_height(&sky);
    let tracer = smoke(&sky);
    let energy = static_energy(&sky);
    assert!(sky.cells().iter().all(|a| a.cloud == 0.0 && a.rain == 0.0));
    sky.step(150.0).unwrap();
    assert!(mean_height(&sky) > z + 2.0);
    assert!(sky.cells().iter().any(|a| a.cloud > 0.0001));
    assert!(sky.cells().iter().any(|a| a.rain > 1e-6));
    assert!((sky.water() + sky.fallout() - water).abs() < water * 1e-12);
    assert!((smoke(&sky) - tracer).abs() < tracer * 1e-12);
    assert!((static_energy(&sky) - energy).abs() < energy * 1e-12);
}

#[test]
fn invalid_and_unaffordable_steps_leave_the_atmosphere_unchanged() {
    assert!(Atmosphere::plume(usize::MAX).is_err());
    let mut cfg = column();
    assert!(Atmosphere::new(cfg, vec![]).is_err());
    assert!(Atmosphere::new(cfg, vec![Air::dry(f64::NAN); 16]).is_err());
    cfg.fall_speed = 1e9;
    let mut sky = Atmosphere::new(cfg, vec![Air::dry(290.0); 16]).unwrap();
    let cells = sky.cells().to_vec();
    for duration in [0.0, -1.0, f64::NAN, f64::INFINITY, 1.0] {
        assert!(sky.step(duration).is_err());
        assert_eq!(sky.time(), 0.0);
        assert_eq!(sky.cells(), cells);
    }
    let extreme = Air {
        cloud: 0.001,
        ..Air::dry(240.1)
    };
    let mut sky = Atmosphere::new(column(), vec![extreme; 16]).unwrap();
    assert!(sky.step(0.01).is_err());
    assert_eq!(sky.cells(), &[extreme; 16]);
    assert_eq!(sky.time(), 0.0);
}
