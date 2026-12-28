use physis_sim::gas::{Boundary, Cell, FiniteRate, Gas, Species};
use std::f64::consts::TAU;

fn box_at_rest(n: usize, boundary: Boundary) -> Gas {
    Gas::from_fn([n, 1, 1], [1.; 3], 1.4, [boundary; 3], |_| {
        Cell::still(1., 100000.)
    })
    .unwrap()
}

#[test]
fn discrete_fourier_mode_has_correct_flux_and_periodic_seam() {
    let n = 32;
    let mut gas = box_at_rest(n, Boundary::Periodic)
        .with_finite_rate(FiniteRate::default(), |[i, _, _]| Species {
            fuel: 0.5 + 0.4 * (TAU * i as f64 / n as f64).cos(),
            ..Default::default()
        })
        .unwrap()
        .with_species_diffusion(0.5)
        .unwrap();
    let dt = 1e-5;
    assert_eq!(gas.step(dt).unwrap(), 1);
    let ratio = 1. - 4. * dt * 0.5 * (n as f64).powi(2) * (TAU / (2 * n) as f64).sin().powi(2);
    for i in 0..n {
        let exact = 0.5 + ratio * 0.4 * (TAU * i as f64 / n as f64).cos();
        assert!((gas.species_density(i).unwrap().fuel - exact).abs() < 1e-14);
    }
    assert!((gas.species_masses().unwrap().fuel - 0.5).abs() < 1e-14);
}

#[test]
fn initially_separate_gases_only_react_when_mixed() {
    for diffusivity in [0., 0.1, 200.] {
        let mut gas = box_at_rest(16, Boundary::Wall)
            .with_finite_rate(
                FiniteRate {
                    activation_temperature: 0.,
                    ..Default::default()
                },
                |[i, _, _]| Species {
                    fuel: if i < 8 { 1. } else { 0. },
                    oxidizer: if i < 8 { 0. } else { 1. },
                    products: 0.,
                },
            )
            .unwrap()
            .with_species_diffusion(diffusivity)
            .unwrap();
        let energy = gas.totals()[4] + gas.chemical_energy();
        gas.step(0.0001).unwrap();
        let species = gas.species_masses().unwrap();
        assert_eq!(species.products > 0., diffusivity > 0.);
        for m in [species.fuel, species.oxidizer] {
            assert!((m + 0.5 * species.products - 0.5).abs() < 1e-12);
        }
        assert!(((gas.totals()[4] + gas.chemical_energy()) / energy - 1.).abs() < 1e-12);
    }
}

#[test]
fn uniform_mass_fraction_stays_fixed_at_a_density_jump() {
    let mut gas = Gas::from_fn([16, 1, 1], [1.; 3], 1.4, [Boundary::Wall; 3], |p| {
        Cell::still(if p[0] < 0.5 { 1. } else { 5. }, 1e5)
    })
    .unwrap()
    .with_finite_rate(FiniteRate::default(), |_| Species {
        fuel: 0.37,
        ..Default::default()
    })
    .unwrap()
    .with_species_diffusion(0.5)
    .unwrap();
    gas.step(1e-4).unwrap();
    for (i, c) in gas.cells().enumerate() {
        assert!((gas.species_density(i).unwrap().fuel / c.density - 0.37).abs() < 1e-13);
    }
    assert!(gas.with_species_diffusion(0.1).is_err());
    assert!(
        box_at_rest(16, Boundary::Wall)
            .with_species_diffusion(0.1)
            .is_err()
    );
}

#[test]
fn delayed_heat_follows_first_order_decay_after_fuel_exhaustion() {
    let lifetime = 0.0001;
    let mut gas = box_at_rest(8, Boundary::Wall)
        .with_finite_rate(
            FiniteRate {
                activation_temperature: 0.,
                rate_constant: 1e15,
                ..Default::default()
            },
            |_| Species {
                fuel: 0.25,
                oxidizer: 0.5,
                products: 0.02,
            },
        )
        .unwrap()
        .with_intermediate(lifetime, 0.5)
        .unwrap();
    let initial = gas.total_energy();
    gas.step(1e-6).unwrap();
    let first = gas.intermediate_mass().unwrap();
    assert!(first > 0.49 && first < 0.5);
    assert_eq!(gas.species_masses().unwrap().fuel, 0.);
    gas.step(lifetime).unwrap();
    let second = gas.intermediate_mass().unwrap();
    assert!((second - first * (-1_f64).exp()).abs() < 1e-13);
    assert!((gas.total_energy() / initial - 1.).abs() < 1e-13);
    assert!((gas.species_masses().unwrap().products + second - 0.52).abs() < 1e-13);
    assert!((gas.chemical_energy() + gas.heat_released() - 125000.).abs() < 1e-8);
}

#[test]
fn reaction_and_intermediate_transport_conserve_both_mass_and_energy() {
    let mut gas = box_at_rest(16, Boundary::Periodic)
        .with_finite_rate(
            FiniteRate {
                activation_temperature: 0.,
                ..Default::default()
            },
            |[i, _, _]| Species {
                fuel: if i < 8 { 0.5 } else { 0. },
                oxidizer: 0.5,
                products: 0.,
            },
        )
        .unwrap()
        .with_intermediate(0.0002, 0.75)
        .unwrap()
        .with_species_diffusion(0.2)
        .unwrap();
    let initial = gas.total_energy();
    let mut sampled = gas.clone();
    gas.step(0.0001).unwrap();
    sampled
        .step_sampled(0.0001, 13, &mut |sample| {
            let m = sample.species_masses().unwrap();
            let mass = m.fuel + m.oxidizer + m.products + sample.intermediate_mass().unwrap();
            assert!((mass - 0.75).abs() < 1e-12);
            assert!((sample.total_energy() / initial - 1.).abs() < 1e-12);
            assert!((sample.chemical_energy() + sample.heat_released() - 125000.).abs() < 1e-7);
            Ok(())
        })
        .unwrap();
    assert_eq!(gas.intermediate_density(), sampled.intermediate_density());
    assert!(gas.intermediate_density().unwrap()[8] > 0.);
}
