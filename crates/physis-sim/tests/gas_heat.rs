//! Independent analytical checks and conservation ledgers for heat transfer.
use physis_sim::gas::{Boundary, Cell, FiniteRate, Gas, HeatTransfer, Species};
use std::f64::consts::TAU;

fn approx(actual: f64, expected: f64, tol: f64) {
    assert!((actual - expected).abs() <= tol, "{actual} vs {expected}");
}

#[test]
fn isobaric_contact_conducts_at_second_order_in_space() {
    // A stationary contact at fixed pressure has no HLLC mass or
    // energy flux. Its initial energy slope is k T'' alone.
    for boundary in [Boundary::Wall, Boundary::Periodic] {
        let error = |n| {
            let temperature = |x: f64| 2. + 0.5 * x.cos();
            let mut gas = Gas::from_fn([n, 1, 1], [TAU, 1., 1.], 2., [boundary; 3], |x| {
                Cell::still(1. / temperature(x[0]), 1.)
            })
            .unwrap()
            .with_heat_transfer(HeatTransfer {
                gas_constant: 1.,
                conductivity: 1.,
                ..Default::default()
            })
            .unwrap();
            let before = gas.total_energy();
            let dt = 1e-5;
            assert_eq!(gas.step(dt).unwrap(), 1);
            approx(gas.total_energy(), before, 1e-13);
            assert_eq!(gas.radiated_energy(), 0.);
            gas.cells()
                .enumerate()
                .map(|(i, c)| {
                    let x = (i as f64 + 0.5) * TAU / n as f64;
                    approx(c.density, 1. / temperature(x), 1e-14);
                    ((c.pressure - 1.) / dt + 0.5 * x.cos()).abs()
                })
                .fold(0., f64::max)
        };
        let ratio = error(32) / error(64);
        assert!((3.9..4.1).contains(&ratio), "{ratio}");
    }
}

fn uniform(t: f64) -> Gas {
    Gas::from_fn([2, 1, 1], [10., 1., 1.], 1.4, [Boundary::Wall; 3], |_| {
        Cell::still(0.001, 0.001 * 287. * t)
    })
    .unwrap()
}

#[test]
fn radiation_to_cold_space_converges_to_the_exact_solution() {
    let error = |steps| {
        let mut g = uniform(1200.)
            .with_heat_transfer(HeatTransfer {
                absorption: 0.01,
                background: 0.,
                ..Default::default()
            })
            .unwrap();
        let before = g.total_energy();
        for _ in 0..steps {
            g.step(0.1 / steps as f64).unwrap();
        }
        let capacity = 0.001 * 287. / 0.4;
        let k = 4. * 5.670374419e-8 * 0.01 / capacity;
        let exact = 1200. / (1. + 3. * k * 0.1 * 1200_f64.powi(3)).cbrt();
        let measured = g.cells().next().unwrap().pressure / (0.001 * 287.);
        approx((g.total_energy() + g.radiated_energy()) / before, 1., 1e-13);
        assert!(g.radiated_energy() > 0.);
        (exact - measured).abs()
    };
    let coarse = error(40);
    let fine = error(80);
    assert!(
        (3.8..4.2).contains(&(coarse / fine)) && fine < 0.01,
        "{coarse} -> {fine}"
    );
}

#[test]
fn radiating_gas_absorbs_heat_without_overshooting() {
    let mut g = uniform(300.)
        .with_heat_transfer(HeatTransfer {
            absorption: 0.01,
            background: 1200.,
            ..Default::default()
        })
        .unwrap();
    let before = g.total_energy();
    g.step(0.1).unwrap();
    let t = g.cells().next().unwrap().pressure / (0.001 * 287.);
    assert!(t > 300. && t <= 1200.);
    assert!(g.radiated_energy() < 0.);
    approx((g.total_energy() + g.radiated_energy()) / before, 1., 1e-13);
}

fn mixture(_: [usize; 3]) -> Species {
    Species {
        fuel: 0.25,
        oxidizer: 0.33,
        products: 0.,
    }
}

#[test]
fn energy_budget_includes_reaction_and_radiation_at_every_sample() {
    let mut gas = Gas::averaged_blast(8, 4.)
        .unwrap()
        .with_finite_rate(FiniteRate::default(), mixture)
        .unwrap()
        .with_heat_transfer(HeatTransfer {
            absorption: 0.04,
            conductivity: 0.1,
            ..Default::default()
        })
        .unwrap();
    let before = gas.total_energy();
    let mut direct = gas.clone();
    let mut count = 0;
    let steps = gas
        .step_sampled(0.0002, 29, &mut |sample| {
            approx(
                (sample.total_energy() + sample.radiated_energy()) / before,
                1.,
                5e-14,
            );
            count += 1;
            Ok(())
        })
        .unwrap();
    assert_eq!(count, 30);
    assert_eq!(steps, direct.step(0.0002).unwrap());
    assert!(gas.radiated_energy() > 0. && gas.heat_released() > 0.);
    assert!(direct.cells().eq(gas.cells()));
    assert_eq!(gas.radiated_energy(), direct.radiated_energy());
}

#[test]
fn invalid_thermal_parameters_are_rejected_and_failed_steps_are_atomic() {
    let base = HeatTransfer::default();
    for model in [
        HeatTransfer {
            gas_constant: 0.,
            ..base
        },
        HeatTransfer {
            conductivity: -1.,
            ..base
        },
        HeatTransfer {
            absorption: f64::NAN,
            ..base
        },
        HeatTransfer {
            background: f64::INFINITY,
            ..base
        },
    ] {
        assert!(uniform(300.).with_heat_transfer(model).is_err());
    }
    let wrong = HeatTransfer {
        gas_constant: 1.,
        conductivity: 1.,
        ..base
    };
    assert!(
        uniform(300.)
            .with_finite_rate(FiniteRate::default(), mixture)
            .unwrap()
            .with_heat_transfer(wrong)
            .is_err()
    );
    assert!(
        uniform(300.)
            .with_heat_transfer(wrong)
            .unwrap()
            .with_finite_rate(FiniteRate::default(), mixture)
            .is_err()
    );
    let mut gas = uniform(300.)
        .with_heat_transfer(HeatTransfer {
            absorption: f64::MAX,
            ..base
        })
        .unwrap();
    let before = gas.total_energy();
    assert!(gas.step(0.01).is_err());
    assert_eq!(gas.time(), 0.);
    assert_eq!(gas.total_energy(), before);
    assert_eq!(gas.radiated_energy(), 0.);
}
