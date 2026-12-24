//! A spinning sphere in a quiescent viscous fluid decays at the Stokes rate.
//!
//! The Brinkman penalty enforces the rotating rigid-body field
//! `v_s = ω × (x − x_c)` on the body faces, and the measured angular impulse
//! slows the sphere. The fitted decay time is compared with the Stokes
//! rotational-drag time `τ = (2/5) m / (8π μ a)`, and the fluid + body
//! angular-momentum ledger is audited on every step.

use std::f64::consts::PI;

use physis_discir::flow3d::{Brinkman3D, Flow3DBody, FlowBounds3D, FlowConfig3D, RigidBody3D};
use physis_discir::{CflControl3D, Grid3D};

const FLUID_DENSITY: f64 = 1.0;
const SOLID_DENSITY: f64 = 500.0;
const MU: f64 = 0.5;
const RADIUS: f64 = 0.02;
const EXTENT: f64 = 0.1;
const VISCOSITY_TIME: f64 = 1.0e-8;
const OMEGA0: f64 = 1.0;

struct Decay {
    tau_fit: f64,
    tau_analytic: f64,
    fit_residual: f64,
    worst_angular_residual: f64,
    steps: usize,
    time: f64,
    omega_end: f64,
}

fn decay_run(n: usize, duration: f64) -> Decay {
    let grid = Grid3D::cube(EXTENT, n).unwrap();
    let config = FlowConfig3D::new(MU / FLUID_DENSITY)
        .with_density(FLUID_DENSITY)
        .with_brinkman(Brinkman3D::new(VISCOSITY_TIME))
        .with_bounds(FlowBounds3D::no_slip())
        .with_pressure_tolerance(1.0e-6);
    let mut body = RigidBody3D::new(
        [0.5 * EXTENT; 3],
        [0.0; 3],
        RADIUS,
        SOLID_DENSITY,
        FLUID_DENSITY,
        [0.0; 3],
    )
    .unwrap();
    body.angular_velocity = [0.0, 0.0, OMEGA0];
    let mut coupled = Flow3DBody::new(grid, config, body).unwrap();
    let cfl = CflControl3D::new(1.0);
    let mut samples: Vec<(f64, f64)> = vec![(0.0, 0.0)];
    let mut worst_angular_residual: f64 = 0.0;
    let mut steps = 0usize;
    while coupled.time() < duration - 1e-12 * duration.max(1.0) {
        let remaining = duration - coupled.time();
        let step = coupled.step(&cfl, remaining, None).unwrap();
        worst_angular_residual = worst_angular_residual.max(step.angular_residual_relative());
        let omega = coupled.body().angular_velocity[2].max(1.0e-12);
        samples.push((coupled.time(), omega.ln()));
        steps += 1;
    }
    let sample_count = samples.len() as f64;
    let mean_t = samples.iter().map(|(t, _)| t).sum::<f64>() / sample_count;
    let mean_y = samples.iter().map(|(_, y)| y).sum::<f64>() / sample_count;
    let covariance: f64 = samples
        .iter()
        .map(|(t, y)| (t - mean_t) * (y - mean_y))
        .sum();
    let variance: f64 = samples.iter().map(|(t, _)| (t - mean_t).powi(2)).sum();
    let slope = covariance / variance;
    let intercept = mean_y - slope * mean_t;
    let fit_residual = samples
        .iter()
        .map(|(t, y)| (y - (intercept + slope * t)).powi(2))
        .sum::<f64>()
        .sqrt()
        / sample_count.sqrt();

    let body = coupled.body();
    let tau_analytic = 0.4 * body.mass() / (8.0 * PI * MU * RADIUS);
    Decay {
        tau_fit: -1.0 / slope,
        tau_analytic,
        fit_residual,
        worst_angular_residual,
        steps,
        time: coupled.time(),
        omega_end: body.angular_velocity[2],
    }
}

#[test]
fn spinning_sphere_decays_at_the_stokes_rate() {
    let decay = decay_run(18, 0.004);
    let error = (decay.tau_fit - decay.tau_analytic).abs() / decay.tau_analytic;
    println!(
        "spin decay: {} steps over {:.4} s, omega {:.4e} -> {:.4e} rad/s; \
         fitted tau {:.6e} s vs analytic {:.6e} s ({:.2}% off), \
         log-fit residual {:.2e}, worst angular-momentum residual {:.2e}",
        decay.steps,
        decay.time,
        OMEGA0,
        decay.omega_end,
        decay.tau_fit,
        decay.tau_analytic,
        100.0 * error,
        decay.fit_residual,
        decay.worst_angular_residual,
    );
    assert!(
        decay.omega_end > 0.0 && decay.omega_end < OMEGA0,
        "the sphere must spin down, omega = {:.4e} rad/s",
        decay.omega_end
    );
    assert!(
        error < 0.10,
        "fitted decay time {:.6e} s is {:.2}% off the Stokes {:.6e} s",
        decay.tau_fit,
        100.0 * error,
        decay.tau_analytic
    );
    assert!(
        decay.fit_residual < 1.0e-2,
        "the measured decay is not exponential: log-fit residual {:.3e}",
        decay.fit_residual
    );
    assert!(
        decay.worst_angular_residual < 1.0e-10,
        "worst body + fluid angular-momentum residual {:.3e} exceeds 1e-10",
        decay.worst_angular_residual
    );
}
