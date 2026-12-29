//! Independent budget and microphysics checks for the moist-air model.
use physis_sim::weather::{Air, Atmosphere, Atmosphere3D, AtmosphereConfig};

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
            .map(|(i, a)| enthalpy(a) + 9.80665 * 1000.0 * (i / n) as f64 / n as f64)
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

#[test]
fn volume_settling_flux_scales_with_ground_area() {
    let cfg = column();
    let cell = Air {
        rain: 0.001,
        ..Air::dry(290.0)
    };
    let mut sky = Atmosphere3D::new(cfg, vec![cell; 64]).unwrap();
    let initial = 1.2 * cfg.side.powi(3) * cell.rain;
    assert!((sky.water() - initial).abs() < initial * 1e-14);
    sky.step(1.0).unwrap();
    let expected = 1.2 * cfg.side.powi(2) * cell.rain * cfg.fall_speed;
    assert!((sky.fallout() - expected).abs() < 1e-11);
    assert!((sky.water() + sky.fallout() - initial).abs() < initial * 1e-14);
    assert_eq!(sky.flow().velocity().max_speed(), 0.);
}

#[test]
fn unsaturated_rain_decays_exponentially_and_cools_the_air() {
    let mut cfg = column();
    cfg.fall_speed = 0.0;
    cfg.rain_evaporation = 3.0;
    let cell = Air {
        rain: 0.001,
        ..Air::dry(295.0)
    };
    let mut sky = Atmosphere3D::new(cfg, vec![cell; 64]).unwrap();
    let initial = sky.water();
    sky.step(cfg.rain_evaporation * 2_f64.ln()).unwrap();
    for c in sky.cells() {
        assert!((c.rain - cell.rain / 2.0).abs() < 1e-14);
        assert!((c.vapor - cell.rain / 2.0).abs() < 1e-14);
        assert!(c.temperature < cell.temperature);
        assert!((enthalpy(c) - enthalpy(&cell)).abs() < 1e-8);
    }
    assert!((sky.water() - initial).abs() < initial * 1e-14);
}

#[test]
fn rain_evaporation_stops_at_saturation_and_respects_cloud_water() {
    let mut cfg = column();
    cfg.fall_speed = 0.0;
    cfg.rain_evaporation = 0.01;
    let cell = Air {
        cloud: 0.001,
        rain: 0.02,
        ..Air::dry(290.0)
    };
    let mut sky = Atmosphere::new(cfg, vec![cell; 16]).unwrap();
    sky.step(1.0).unwrap();
    let c = sky.cells()[0];
    assert!(c.rain < cell.rain && c.rain > 0.);
    assert!(c.cloud < 1e-14);
    assert!((c.vapor + c.rain - cell.cloud - cell.rain).abs() < 1e-14);
    assert!((enthalpy(&c) - enthalpy(&cell)).abs() < 1e-8);
    sky.step(1.0).unwrap();
    assert!((sky.cells()[0].rain - c.rain).abs() < 1e-14);
}

#[test]
fn negative_wind_carries_smoke_across_the_periodic_x_boundary_only() {
    let mut cfg = column();
    cfg.wind = -2.0;
    let mut cells = vec![Air::dry(295.0); 64];
    let origin = 4 + 2 * 16;
    cells[origin].smoke = 1.0;
    let mut sky = Atmosphere3D::new(cfg, cells).unwrap();
    sky.step(1.0).unwrap();
    let drift = -cfg.wind / (cfg.side / 4.0);
    assert!((sky.cells()[origin + 3].smoke - drift).abs() < drift.powi(2));
    let tracer = sky.cells()[origin..origin + 4]
        .iter()
        .map(|a| a.smoke)
        .sum::<f64>();
    assert!((tracer - 1.0).abs() < 1e-14);
    assert_eq!(sky.water(), 0.);
}

#[test]
fn moist_volume_forms_a_rising_plume_with_balanced_water_smoke_and_energy() {
    let n = 10;
    let mut sky = Atmosphere3D::plume(n).unwrap();
    let dx = sky.config().side / n as f64;
    let budgets = |sky: &Atmosphere3D| {
        let mut tracer = 0.;
        let mut height = 0.;
        let mut energy = 0.;
        for (index, c) in sky.cells().iter().enumerate() {
            let z = (0.5 + (index / (n * n)) as f64) * dx;
            tracer += c.smoke;
            height += c.smoke * z;
            energy += enthalpy(c) + 9.80665 * z;
        }
        (tracer, height / tracer, energy)
    };
    let (tracer, height, energy) = budgets(&sky);
    let water = sky.water();
    sky.step(180.0).unwrap();
    let (new_tracer, new_height, new_energy) = budgets(&sky);
    assert!(new_height > height + 2.0 * dx);
    assert!((new_tracer - tracer).abs() < tracer * 1e-12);
    assert!((new_energy - energy).abs() < energy * 1e-12);
    assert!((sky.water() + sky.fallout() - water).abs() < water * 1e-12);
    assert!(sky.cells().iter().any(|a| a.cloud > 0.0001));
    assert!(sky.cells().iter().any(|a| a.rain > 1e-6));
    assert!(sky.fallout() > 0.);
    let v = sky.flow().velocity();
    assert!(v.divergence().max_abs() < 1e-9);
    // A round thermal induces a symmetric return flow along both horizontal axes.
    let mut return_flow = 0_f64;
    for (i, j, k) in sky.flow().grid().iter_cells() {
        let x = v.x_at(i as isize, j as isize, k as isize);
        let y = v.y_at(j as isize, i as isize, k as isize);
        return_flow = return_flow.max(x.abs());
        assert!((x - y).abs() < 1e-7);
    }
    assert!(return_flow > 0.1);
}

#[test]
fn volume_rejects_oversized_grids_and_unphysical_parameters() {
    assert!(Atmosphere3D::plume(65).is_err());
    assert!(Atmosphere3D::plume(usize::MAX).is_err());
    assert!(Atmosphere3D::new(column(), vec![Air::dry(295.0); 16]).is_err());
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut cfg = column();
        cfg.wind = value;
        assert!(Atmosphere3D::plume_with(cfg, true).is_err());
    }
    for value in [-1.0, f64::NAN, f64::INFINITY] {
        let mut cfg = column();
        cfg.rain_evaporation = value;
        assert!(Atmosphere3D::plume_with(cfg, false).is_err());
    }
}

#[test]
fn transverse_smoke_diffusion_matches_the_periodic_fourier_mode() {
    let mut cfg = column();
    cfg.mixing = 5.0;
    let dx = cfg.side / cfg.n as f64;
    let wavenumber = std::f64::consts::TAU / cfg.n as f64;
    let cells = (0..cfg.n.pow(3))
        .map(|index| {
            let y = (index / cfg.n % cfg.n) as f64;
            Air {
                smoke: 1.0 + (wavenumber * y).cos(),
                ..Air::dry(295.)
            }
        })
        .collect();
    let mut sky = Atmosphere3D::new(cfg, cells).unwrap();
    let dt = 0.5;
    sky.step(dt).unwrap();
    // The discrete Laplacian damps the mode at 4D sin²(k/2) / dx².
    // A second-order time step has a cubic local truncation error.
    let decay = 4.0 * cfg.mixing * (0.5 * wavenumber).sin().powi(2) * dt / dx.powi(2);
    for (index, c) in sky.cells().iter().enumerate() {
        let y = (index / cfg.n % cfg.n) as f64;
        let expected = 1.0 + (wavenumber * y).cos() * (-decay).exp();
        assert!((c.smoke - expected).abs() < decay.powi(3) / 6.);
    }
    assert_eq!(sky.flow().velocity().max_speed(), 0.0);
}

#[test]
fn background_profile_matches_prescribed_humidity_and_temperature_inversion() {
    for lapse in [-0.005, 0., 0.012] {
        let mut cfg = AtmosphereConfig::new(8);
        cfg.lapse_rate = lapse;
        cfg.humidity = 0.55;
        let sky = Atmosphere3D::plume_with(cfg, false).unwrap();
        for (k, layer) in sky.cells().chunks_exact(64).enumerate() {
            let z = (k as f64 + 0.5) * 125.;
            let t = 295. - lapse * z;
            let p = if lapse == 0. {
                101325. * (-9.80665 * z / (287.05 * t)).exp()
            } else {
                101325. * (t / 295.).powf(9.80665 / (287.05 * lapse))
            };
            let tc = t - 273.15;
            let es = 611.2 * (17.67 * tc / (tc + 243.5)).exp();
            let saturation = 0.622 * es / (p - es);
            assert_eq!(layer[0].smoke, 0.);
            assert!((layer[0].temperature - t).abs() < 1e-12);
            assert!((layer[0].vapor / saturation - cfg.humidity).abs() < 1e-12);
        }
    }
}

#[test]
fn surface_fluxes_supply_the_prescribed_heat_and_water_per_unit_area() {
    let mut cfg = column();
    cfg.surface_heat = -100.;
    cfg.surface_latent = 210.;
    let duration = 7.5;
    let cell = Air::dry(290.);
    let dz = cfg.side / cfg.n as f64;
    let expected_t = cell.temperature + duration * cfg.surface_heat / (1.2 * dz * 1004.);
    let expected_q = duration * cfg.surface_latent / (1.2 * dz * 2.5e6);
    let mut slice = Atmosphere::new(cfg, vec![cell; 16]).unwrap();
    let mut volume = Atmosphere3D::new(cfg, vec![cell; 64]).unwrap();
    let slice_start = slice.moist_static_energy();
    let volume_start = volume.moist_static_energy();
    slice.step(duration).unwrap();
    volume.step(duration).unwrap();
    for cells in [slice.cells(), volume.cells()] {
        for (index, a) in cells.iter().enumerate() {
            if index < cells.len() / cfg.n {
                assert!((a.temperature - expected_t).abs() < 1e-12);
                assert!((a.vapor - expected_q).abs() < 1e-15);
            } else {
                assert_eq!(a.vapor, 0.);
                assert_eq!(a.temperature, cell.temperature);
            }
        }
    }
    let water = cfg.surface_latent * duration * cfg.side / 2.5e6;
    let energy = (cfg.surface_latent + cfg.surface_heat) * duration * cfg.side;
    assert!((slice.water() - water).abs() < 1e-13);
    assert!((volume.water() - water * cfg.side).abs() < 1e-12);
    assert!((slice.moist_static_energy() - slice_start - energy).abs() < slice_start * 1e-14);
    assert!(
        (volume.moist_static_energy() - volume_start - energy * cfg.side).abs()
            < volume_start * 1e-14
    );
    assert_eq!(slice.flow().velocity().max_speed(), 0.);
    assert_eq!(volume.flow().velocity().max_speed(), 0.);
}

#[test]
fn rain_collects_subthreshold_cloud_water_without_latent_heating() {
    let mut cfg = column();
    cfg.fall_speed = 0.;
    let initial = Air {
        vapor: 0.015,
        cloud: 0.001,
        rain: 0.004,
        ..Air::dry(280.)
    };
    let mut base = Atmosphere::new(cfg, vec![initial; 16]).unwrap();
    cfg.warm_rain = true;
    let mut warm = Atmosphere::new(cfg, vec![initial; 16]).unwrap();
    base.step(1.).unwrap();
    warm.step(1.).unwrap();
    for (c, reference) in warm.cells().iter().zip(base.cells()) {
        let expected = reference.cloud * (-2.2 * initial.rain.powf(0.875)).exp();
        assert!(reference.cloud > 0.);
        assert!((c.cloud - expected).abs() < 1e-14);
        assert!(c.rain > reference.rain);
        assert!((c.rain + c.cloud - reference.rain - reference.cloud).abs() < 1e-14);
        assert_eq!(c.temperature, reference.temperature);
        assert_eq!(c.vapor, reference.vapor);
    }
}

#[test]
fn warm_rain_ground_flux_depends_on_drop_concentration() {
    let mut cfg = column();
    cfg.warm_rain = true;
    let mut previous = 0.;
    for rain in [0.0001, 0.001, 0.005] {
        let cell = Air {
            rain,
            ..Air::dry(290.)
        };
        let mut sky = Atmosphere3D::new(cfg, vec![cell; 64]).unwrap();
        let start = sky.water();
        sky.step(1.).unwrap();
        let speed = sky.fallout() / (1.2 * cfg.side.powi(2) * rain);
        let expected = 36.34 * (0.001 * 1.2 * rain).powf(0.1364);
        assert!((speed - expected).abs() < 1e-12);
        assert!(speed > previous);
        previous = speed;
        sky.step(80.).unwrap();
        assert!(sky.fallout() > 0.9 * start);
        assert!((sky.water() + sky.fallout() - start).abs() < start * 1e-12);
    }
}

#[test]
fn unstable_layer_mixes_vertical_smoke_while_an_inversion_prevents_it() {
    let mut cfg = column();
    cfg.mixing_length = 8.;
    let dz = cfg.side / cfg.n as f64;
    for lapse in [0.014, -0.005] {
        let cells = (0..16)
            .map(|i| Air {
                smoke: if i < 4 { 1. } else { 0. },
                ..Air::dry(295. - lapse * (i / 4) as f64 * dz)
            })
            .collect();
        let mut sky = Atmosphere::new(cfg, cells).unwrap();
        sky.step(1.).unwrap();
        let n_sq = 9.80665 / 295. * (9.80665 / 1004. - lapse);
        let diffusivity = cfg.mixing_length.powi(2) * (-4.0 * n_sq).max(0.).sqrt();
        let r = diffusivity / dz.powi(2);
        // Two stages with a no-flux bottom face and an initial unit jump.
        let expected = 1. - r + r.powi(2);
        assert!((sky.cells()[0].smoke - expected).abs() < 1e-13);
        assert_eq!(sky.flow().velocity().max_speed(), 0.0);
    }
}

#[test]
fn forced_warm_rain_volume_closes_energy_and_moisture_budgets() {
    let mut cfg = AtmosphereConfig::new(8);
    cfg.humidity = 0.975;
    cfg.lapse_rate = 0.008;
    cfg.wind = 0.5;
    cfg.surface_heat = 80.;
    cfg.surface_latent = 165.;
    cfg.mixing_length = 30.;
    cfg.warm_rain = true;
    cfg.rain_evaporation = 45.;
    let mut sky = Atmosphere3D::plume_with(cfg, false).unwrap();
    let water = sky.water();
    let energy = sky.moist_static_energy();
    let smoke = |s: &Atmosphere3D| s.cells().iter().map(|a| a.smoke).sum::<f64>();
    let tracer = smoke(&sky);
    sky.step(180.).unwrap();
    assert!(sky.cells().iter().any(|a| a.cloud > 0.0001));
    assert!(sky.cells().iter().any(|a| a.rain > 1e-6));
    assert!(sky.fallout() > 0.);
    assert_eq!(sky.surface_water(), 165. * 1e6 * 180. / 2.5e6);
    assert_eq!(sky.surface_energy(), 245. * 1e6 * 180.);
    assert!((sky.water() + sky.fallout() - water - sky.surface_water()).abs() < water * 1e-12);
    assert!((sky.moist_static_energy() - energy - sky.surface_energy()).abs() < energy * 1e-12);
    assert!((smoke(&sky) - tracer).abs() < tracer * 1e-12);
}

#[test]
fn invalid_profiles_and_fluxes_are_rejected_and_failed_heating_is_atomic() {
    let defaults = column();
    for cfg in [
        AtmosphereConfig {
            humidity: 1.01,
            ..defaults
        },
        AtmosphereConfig {
            humidity: f64::NAN,
            ..defaults
        },
        AtmosphereConfig {
            lapse_rate: -0.011,
            ..defaults
        },
        AtmosphereConfig {
            lapse_rate: 0.016,
            ..defaults
        },
        AtmosphereConfig {
            surface_latent: -1.,
            ..defaults
        },
        AtmosphereConfig {
            surface_heat: f64::INFINITY,
            ..defaults
        },
        AtmosphereConfig {
            mixing_length: -0.1,
            ..defaults
        },
    ] {
        assert!(Atmosphere::plume_with(cfg, false).is_err());
        assert!(Atmosphere3D::plume_with(cfg, false).is_err());
    }
    let mut cfg = defaults;
    cfg.surface_latent = 1.;
    assert!(Atmosphere3D::plume_with(cfg, true).is_err());
    cfg.surface_heat = 1e8;
    let mut sky = Atmosphere::plume_with(cfg, false).unwrap();
    let cells = sky.cells().to_vec();
    assert!(sky.step(1.).is_err());
    assert_eq!(sky.cells(), cells);
    assert_eq!(sky.time(), 0.);
    assert_eq!(sky.surface_water(), 0.);
    assert_eq!(sky.surface_energy(), 0.);
}

#[test]
fn stationary_dry_air_is_unchanged_at_both_temperature_limits() {
    for (n, t) in [(8, 240.), (14, 330.)] {
        let mut cfg = AtmosphereConfig::new(n);
        cfg.mixing = 0.;
        cfg.fall_speed = 0.;
        let cells = vec![Air::dry(t); n * n];
        let mut sky = Atmosphere::new(cfg, cells.clone()).unwrap();
        sky.step(1.).unwrap();
        assert_eq!(sky.cells(), cells);
    }
}

#[test]
fn short_surface_pulse_integrates_before_area_scaling() {
    let mut cfg = AtmosphereConfig::new(4);
    cfg.mixing = 0.;
    cfg.surface_heat = 1e307;
    cfg.surface_latent = 1e307;
    let mut sky = Atmosphere::new(cfg, vec![Air::dry(290.); 16]).unwrap();
    let before = sky.moist_static_energy();
    sky.step(1e-307).unwrap();
    // Each flux contributes 1 J/m² over a 1000 m wide strip.
    assert!((sky.surface_energy() - 2000.).abs() < 1e-10);
    assert!((sky.surface_water() - 1000. / 2.5e6).abs() < 1e-15);
    assert!((sky.moist_static_energy() - before - 2000.).abs() < 1e-3);
    assert!((sky.water() - sky.surface_water()).abs() < 1e-15);
}
