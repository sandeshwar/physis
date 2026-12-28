//! Free-surface checks in SI units.
use physis_sim::liquid::{Liquid, LiquidConfig, Particle};

fn isolated() -> LiquidConfig {
    let mut cfg = LiquidConfig::water([1.0; 3], 0.05);
    cfg.gravity = [0.0; 3];
    cfg
}

#[test]
fn droplet_follows_the_exact_ballistic_trajectory() {
    let cfg = LiquidConfig::water([1.0; 3], 0.05);
    let mut p = Particle::at_rest([0.5; 3]);
    p.velocity = [0.6, -0.5, 0.0];
    let mut fluid = Liquid::new(cfg, vec![p]).unwrap();
    let dt = 0.15;
    assert!(fluid.step(dt).unwrap() > 100);
    let end = fluid.particles()[0];
    for k in 0..3 {
        let x = p.position[k] + dt * p.velocity[k] + 0.5 * cfg.gravity[k] * dt * dt;
        assert!((end.position[k] - x).abs() < 1e-12);
        assert!((end.velocity[k] - p.velocity[k] - cfg.gravity[k] * dt).abs() < 1e-12);
    }
    assert_eq!(fluid.time(), dt);
    assert!((fluid.mass() - 0.125).abs() < 1e-14);
}

#[test]
fn wall_reflects_normal_component_and_retains_tangential_velocity() {
    let mut cfg = isolated();
    cfg.wall_restitution = 0.6;
    cfg.viscosity = 0.0;
    cfg.artificial_viscosity = 0.0;
    let p = Particle {
        position: [0.095, 0.5, 0.5],
        velocity: [-2.0, 1.0, 0.0],
    };
    let mut fluid = Liquid::new(cfg, vec![p]).unwrap();
    fluid.step(0.06).unwrap();
    let end = fluid.particles()[0];
    // The centre reaches x=0.025 at t=0.035, then returns for 25 ms.
    assert!((end.position[0] - 0.055).abs() < 1e-12);
    assert!((end.position[1] - 0.56).abs() < 1e-12);
    assert_eq!(end.velocity, [1.2, 1.0, 0.0]);
}

#[test]
fn regular_packing_recovers_reference_density_even_at_tank_corners() {
    let mut cfg = isolated();
    cfg.bounds = [0.25; 3];
    let mut samples = vec![];
    for k in 0..5 {
        for j in 0..5 {
            for i in 0..5 {
                samples.push(Particle::at_rest(
                    [i, j, k].map(|x| (x as f64 + 0.5) * cfg.spacing),
                ));
            }
        }
    }
    let mut pool = Liquid::new(cfg, samples).unwrap();
    for density in pool.densities().unwrap() {
        assert!((density - cfg.rest_density).abs() < 1e-10);
    }
    pool.step(0.002).unwrap();
    for p in pool.particles() {
        assert!(p.velocity.iter().all(|v| v.abs() < 1e-11));
    }
    assert!((pool.mass() - cfg.rest_density * 0.25_f64.powi(3)).abs() < 1e-12);
}

#[test]
fn pressure_expands_a_compressed_drop_without_net_impulse() {
    let cfg = isolated();
    let mut samples = vec![];
    for k in -1..=1 {
        for j in -1..=1 {
            for i in -1..=1 {
                samples.push(Particle::at_rest(
                    [i, j, k].map(|n| 0.5 + 0.96 * cfg.spacing * n as f64),
                ));
            }
        }
    }
    let mut liquid = Liquid::new(cfg, samples).unwrap();
    assert!(liquid.densities().unwrap()[13] > cfg.rest_density);
    liquid.step(0.004).unwrap();
    let p = liquid.particles();
    for d in 0..3 {
        let total: f64 = p.iter().map(|p| p.velocity[d]).sum();
        assert!(total.abs() < 1e-12);
        assert!(p[0].position[d] < 0.452);
        assert!((p[0].position[d] + p[26].position[d] - 1.0).abs() < 1e-12);
    }
}

#[test]
fn viscosity_dissipates_relative_motion_across_hash_bins() {
    let mut cfg = isolated();
    cfg.viscosity = 0.05;
    cfg.artificial_viscosity = 0.0;
    // The bin boundary is x=4*2h=0.48. Isolated pairs have zero pressure.
    let mut fluid = Liquid::new(
        cfg,
        vec![
            Particle {
                position: [0.45, 0.5, 0.5],
                velocity: [1.0, 0.0, 0.0],
            },
            Particle {
                position: [0.51, 0.5, 0.5],
                velocity: [-1.0, 0.0, 0.0],
            },
        ],
    )
    .unwrap();
    fluid.step(0.004).unwrap();
    let v = fluid.particles()[0].velocity[0];
    assert!((0.0..0.95).contains(&v), "{v}");
    assert_eq!(v, -fluid.particles()[1].velocity[0]);
}

#[test]
fn drop_transfers_momentum_to_a_free_surface() {
    let mut cfg = isolated();
    cfg.bounds = [0.3, 0.3, 0.6];
    cfg.sound_speed = 20.0;
    let mut samples = vec![];
    for k in 0..2 {
        for j in 0..6 {
            for i in 0..6 {
                samples.push(Particle::at_rest(
                    [i, j, k].map(|x| (x as f64 + 0.5) * cfg.spacing),
                ));
            }
        }
    }
    let pool_len = samples.len();
    for k in 0..3 {
        for j in -1..=1 {
            for i in -1..=1 {
                samples.push(Particle {
                    position: [
                        0.15 + i as f64 * 0.05,
                        0.15 + j as f64 * 0.05,
                        0.18 + k as f64 * 0.05,
                    ],
                    velocity: [0.0, 0.0, -2.0],
                });
            }
        }
    }
    let mut sim = Liquid::new(cfg, samples).unwrap();
    let mass = sim.mass();
    sim.step(0.09).unwrap();
    let peak = sim.particles()[..pool_len]
        .iter()
        .map(|p| p.position[2])
        .fold(0.0, f64::max);
    assert!(peak > 0.09, "pool should rise from 0.075 m, got {peak}");
    assert_eq!(sim.mass(), mass);
    for p in sim.particles() {
        for d in 0..3 {
            assert!((0.025..=cfg.bounds[d] - 0.025).contains(&p.position[d]));
            assert!(p.velocity[d].is_finite());
        }
    }
}

#[test]
fn invalid_states_and_time_steps_are_rejected_atomically() {
    let p = Particle::at_rest([0.5; 3]);
    let mut cfg = isolated();
    assert!(Liquid::new(cfg, vec![]).is_err());
    assert!(Liquid::new(cfg, vec![p, p]).is_err());
    assert!(Liquid::new(cfg, vec![Particle::at_rest([0.0; 3])]).is_err());
    cfg.viscosity = f64::NAN;
    assert!(Liquid::new(cfg, vec![p]).is_err());
    let mut fluid = Liquid::new(isolated(), vec![p]).unwrap();
    for dt in [f64::NAN, f64::INFINITY, -1.0, 0.0, 1e200] {
        assert!(fluid.step(dt).is_err());
        assert_eq!(fluid.time(), 0.0);
        assert_eq!(fluid.particles(), &[p]);
    }
}
