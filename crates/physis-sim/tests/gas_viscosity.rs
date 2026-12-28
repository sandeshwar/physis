use physis_sim::gas::{Boundary, Cell, Gas};
use std::f64::consts::TAU;

fn shear(n: usize, nu: f64, cs: f64) -> Gas {
    Gas::from_fn([n, 1, 1], [1.; 3], 1.4, [Boundary::Periodic; 3], |x| Cell {
        velocity: [0., (TAU * x[0]).sin(), 0.],
        ..Cell::still(1., 1.)
    })
    .unwrap()
    .with_viscosity(nu, cs)
    .unwrap()
}

#[test]
fn tangential_shear_decays_into_heat_at_the_discrete_fourier_rate() {
    let n = 32;
    let mut gas = shear(n, 0.04, 0.);
    let before = gas.totals();
    let dt = 1e-4;
    assert_eq!(gas.step(dt).unwrap(), 1);
    let attenuation = 1. - dt * 0.04 * 4. * (n as f64 * (TAU / (2 * n) as f64).sin()).powi(2);
    for (i, c) in gas.cells().enumerate() {
        let exact = attenuation * (TAU * (i as f64 + 0.5) / n as f64).sin();
        assert!((exact - c.velocity[1]).abs() < 1e-14);
        assert!(c.pressure >= 1. - 1e-14);
    }
    assert!((before[4] - gas.totals()[4]).abs() < 1e-14);
}

#[test]
fn subgrid_shear_scales_as_coefficient_squared_and_conserves_energy() {
    let result = |cs| {
        let mut gas = shear(48, 0., cs);
        let old = gas.totals();
        let v = gas.cells().next().unwrap().velocity[1];
        assert_eq!(gas.step(1e-4).unwrap(), 1);
        for (x, y) in gas.totals().into_iter().zip(old) {
            assert!((x - y).abs() < 1e-14);
        }
        v - gas.cells().next().unwrap().velocity[1]
    };
    let loss = result(0.1);
    assert!(loss > 1e-9);
    assert!((result(0.2) / loss - 4.).abs() < 1e-7);
    assert!(result(0.).abs() < 1e-15);
}

#[test]
fn periodic_3d_stress_conserves_all_five_integrals() {
    let mut gas = Gas::from_fn(
        [7, 9, 11],
        [1., 2., 3.],
        1.4,
        [Boundary::Periodic; 3],
        |p| Cell {
            density: 1. + p[0],
            pressure: 1. + p[1],
            velocity: [p[2].sin(), p[0].cos(), p[1].sin()],
        },
    )
    .unwrap()
    .with_viscosity(0.02, 0.16)
    .unwrap();
    let initial = gas.totals();
    gas.step(0.2).unwrap();
    for (x, y) in gas.totals().into_iter().zip(initial) {
        assert!((x - y).abs() < 1e-12);
    }
}

#[test]
fn rejects_invalid_configuration_and_keeps_state_on_failure() {
    for (nu, cs) in [(-1., 0.), (0., f64::NAN), (0., 1.1), (f64::INFINITY, 0.)] {
        assert!(shear(8, 0., 0.).with_viscosity(nu, cs).is_err());
    }
    let mut gas = shear(16, 1e40, 0.);
    let totals = gas.totals();
    assert!(gas.step(1.).is_err());
    assert_eq!(gas.totals(), totals);
    assert_eq!(gas.time(), 0.);
}
