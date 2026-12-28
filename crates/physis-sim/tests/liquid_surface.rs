//! Surface and drag checks for the 3D particle liquid.
use physis_sim::liquid::{Liquid, LiquidConfig, Particle};
use std::f64::consts::PI;

fn water() -> LiquidConfig {
    let mut config = LiquidConfig::water([0.02; 3], 0.001);
    config.gravity = [0.; 3];
    config.surface_tension = 0.072;
    config
}

#[test]
fn cohesion_and_short_range_repulsion_preserve_pair_momentum() {
    for ratio in [0.75, 1.3] {
        let config = water();
        let distance = ratio * config.spacing;
        let pair = [-0.5, 0.5].map(|u| Particle::at_rest([0.01 + u * distance, 0.01, 0.01]));
        let mut liquid = Liquid::new(config, pair.to_vec()).unwrap();
        liquid.step(0.0002).unwrap();
        let (a, b) = (liquid.particles()[0], liquid.particles()[1]);
        assert!(a.velocity[0] * (ratio - 1.) > 0.);
        assert_eq!(a.velocity[0], -b.velocity[0]);
        assert!((a.position[0] + b.position[0] - 0.02).abs() < 1e-12);
    }
}

#[test]
fn strong_capillarity_restricts_steps_even_at_zero_acceleration() {
    let mut cfg = water();
    cfg.sound_speed = 0.1;
    let p = Particle::at_rest([0.01; 3]);
    let mut liquid = Liquid::new(cfg, vec![p]).unwrap();
    let duration = 0.001;
    let n = liquid.step(duration).unwrap();
    let limit = 0.1 * (cfg.rest_density * cfg.spacing.powi(3) / cfg.surface_tension).sqrt();
    assert_eq!(n, (duration / limit).ceil() as usize);
    assert_eq!(liquid.particles()[0], p);
}

#[test]
fn wall_adhesion_scales_as_one_plus_cosine_of_contact_angle() {
    let velocity = |theta| {
        let mut cfg = water();
        cfg.contact_angle = theta;
        let p = Particle::at_rest([0.0007, 0.01, 0.01]);
        let mut liquid = Liquid::new(cfg, vec![p]).unwrap();
        assert_eq!(liquid.step(1e-6).unwrap(), 1);
        liquid.particles()[0].velocity[0]
    };
    assert!(velocity(0.) < 0.);
    assert!((velocity(0.) - 2. * velocity(PI / 2.)).abs() < 1e-12);
    assert_eq!(velocity(PI), 0.);
}

#[test]
fn exposed_particle_tracks_analytic_quadratic_air_resistance() {
    let mut cfg = water();
    cfg.bounds = [1.; 3];
    cfg.air_density = 1.2;
    let p = Particle {
        position: [0.5; 3],
        velocity: [3., 4., 0.],
    };
    let mut liquid = Liquid::new(cfg, vec![p]).unwrap();
    let dt = 0.01;
    liquid.step(dt).unwrap();
    let radius = cfg.spacing * (3. / (4. * PI)).cbrt();
    let k = 3. * 0.47 * cfg.air_density / (8. * cfg.rest_density * radius);
    let factor = 1. / (1. + 5. * dt * k);
    for (v, u) in liquid.particles()[0].velocity.into_iter().zip(p.velocity) {
        assert!((v - u * factor).abs() < 1e-6);
    }
}

#[test]
fn sparse_and_dense_neighbor_search_give_identical_motion() {
    let mut cfg = water();
    cfg.air_density = 1.2;
    let mut points = vec![];
    for i in 0..8 {
        for j in 0..8 {
            for k in 0..8 {
                points.push(Particle {
                    position: [i, j, k].map(|v| 0.006 + 0.001 * v as f64),
                    velocity: [0.1, 0.02, -0.03],
                });
            }
        }
    }
    let mut dense = Liquid::new(cfg, points.clone()).unwrap();
    cfg.bounds = [1e7; 3];
    let mut sparse = Liquid::new(cfg, points).unwrap();
    dense.step(1e-6).unwrap();
    sparse.step(1e-6).unwrap();
    assert_eq!(dense.particles(), sparse.particles());
    // Fully immersed particles feel no aerodynamic drag or net surface force.
    assert!((dense.particles()[3 * 64 + 3 * 8 + 3].velocity[0] - 0.1).abs() < 1e-10);
}

#[test]
fn invalid_surface_parameters_are_rejected() {
    for cfg in [
        LiquidConfig {
            air_density: -1.,
            ..water()
        },
        LiquidConfig {
            surface_tension: f64::NAN,
            ..water()
        },
        LiquidConfig {
            contact_angle: PI + 1.,
            ..water()
        },
    ] {
        assert!(Liquid::new(cfg, vec![Particle::at_rest([0.01; 3])]).is_err());
    }
}
