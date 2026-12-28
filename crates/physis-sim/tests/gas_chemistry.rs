use physis_sim::gas::{Boundary, Cell, FiniteRate, Gas, Species};

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.16e} vs {expected:.16e}, tolerance {tolerance:e}"
    );
}

fn mixture(fuel: f64, oxidizer: f64, products: f64) -> Species {
    Species {
        fuel,
        oxidizer,
        products,
    }
}

fn uniform(temperature: f64, law: FiniteRate, m: Species) -> Gas {
    Gas::from_fn([2, 1, 1], [1.; 3], 1.4, [Boundary::Wall; 3], |_| {
        Cell::still(1., 287. * temperature)
    })
    .unwrap()
    .with_finite_rate(law, |_| m)
    .unwrap()
}

fn check_budget(gas: &Gas, before: &Gas, law: FiniteRate) {
    let start = before.species_masses().unwrap();
    let end = gas.species_masses().unwrap();
    let used = gas.heat_released() / law.heat;
    near(end.fuel, start.fuel - used, 5e-13);
    near(
        end.oxidizer,
        start.oxidizer - used * law.oxidizer_ratio,
        5e-13,
    );
    near(
        end.products,
        start.products + used * (1. + law.oxidizer_ratio),
        5e-13,
    );
    near(gas.total_energy() / before.total_energy(), 1., 5e-13);
    near(gas.totals()[0], before.totals()[0], 5e-13);
    near(gas.chemical_energy(), end.fuel * law.heat, 1e-8);
    near(
        gas.totals()[4] - before.totals()[4],
        gas.heat_released(),
        1e-8,
    );
    for (i, cell) in gas.cells().enumerate() {
        let Species {
            fuel,
            oxidizer,
            products,
        } = gas.species_density(i).unwrap();
        assert!(fuel >= 0. && oxidizer >= 0. && products >= 0.);
        assert!(fuel + oxidizer + products <= cell.density * (1. + 1e-13));
        assert_eq!(gas.unburned_density().unwrap()[i], fuel);
    }
}

#[test]
fn sphere_initial_energy_is_grid_independent_and_reflection_symmetric() {
    let ratio = 8.;
    let volume = 4. / 3. * std::f64::consts::PI * 0.125_f64.powi(3);
    let expected = 1e5 / 0.4 * (1. + volume * (ratio - 1.));
    for n in [8, 9, 10, 14, 20, 31, 48] {
        let gas = Gas::averaged_blast(n, ratio).unwrap();
        near(gas.total_energy() / expected, 1., 1e-13);
        let pressure: Vec<_> = gas.cells().map(|q| q.pressure).collect();
        for (i, &p) in pressure.iter().enumerate() {
            assert!((1e5 - 1e-9..=8e5 + 1e-9).contains(&p));
            assert_eq!(p, pressure[pressure.len() - 1 - i]);
            let [x, y, z] = [i % n, i / n % n, i / n / n];
            assert_eq!(p, pressure[z + n * (y + n * x)]);
        }
    }
    for (n, r) in [(7, 8.), (129, 8.), (usize::MAX, 8.), (8, 1.), (8, f64::NAN)] {
        assert!(Gas::averaged_blast(n, r).is_err());
    }
}

#[test]
fn mass_action_matches_exact_equal_and_unequal_reactant_solutions() {
    let law = FiniteRate {
        rate_constant: 5000.,
        activation_temperature: 0.,
        oxidizer_ratio: 2.,
        ..FiniteRate::default()
    };
    let dt = 0.0002;
    for m in [
        mixture(0.25, 0.5, 0.1),
        mixture(0.25, 0.5 + 1e-15, 0.1),
        mixture(0.1, 0.65, 0.1),
        mixture(0.4, 0.2, 0.2),
    ] {
        let mut gas = uniform(600., law, m);
        let before = gas.clone();
        gas.step(dt).unwrap();
        // O - s F is constant. For unequal reactants, F/O decays as
        // exp(-k (O - s F) t). Equal reactants give dF/dt = -s k F².
        let excess = m.oxidizer - law.oxidizer_ratio * m.fuel;
        let exact = if excess.abs() < 1e-14 {
            m.fuel / (1. + law.oxidizer_ratio * law.rate_constant * m.fuel * dt)
        } else {
            let ratio = m.fuel / m.oxidizer * (-law.rate_constant * excess * dt).exp();
            ratio * excess / (1. - law.oxidizer_ratio * ratio)
        };
        near(gas.species_masses().unwrap().fuel, exact, 5e-14);
        near(
            gas.cells().next().unwrap().pressure,
            287. * 600. + 0.4 * (m.fuel - exact) * law.heat,
            1e-8,
        );
        check_budget(&gas, &before, law);
    }
}

#[test]
fn exhaustion_caps_heat_and_preserves_unavailable_fuel() {
    let law = FiniteRate {
        rate_constant: 1e12,
        oxidizer_ratio: 2.,
        ..FiniteRate::default()
    };
    for m in [
        mixture(0., 0.7, 0.3),
        mixture(0.5, 0., 0.5),
        mixture(0.5, 0.2, 0.3),
        mixture(0.1, 0.6, 0.3),
    ] {
        let mut gas = uniform(800., law, m);
        let before = gas.clone();
        let available = m.fuel.min(m.oxidizer / law.oxidizer_ratio);
        gas.step(0.0001).unwrap();
        near(gas.heat_released(), available * law.heat, 1e-9);
        near(gas.chemical_energy(), (m.fuel - available) * law.heat, 1e-9);
        let released = gas.heat_released();
        gas.step(0.0002).unwrap();
        near(gas.heat_released(), released, 1e-9);
        check_budget(&gas, &before, law);
    }
}

#[test]
fn self_heating_rate_agrees_with_independent_reaction_time_integral() {
    let law = FiniteRate::default();
    let m = mixture(0.4, 0.5, 0.1);
    let t0 = 950.;
    let dt = 0.0004;
    let mut gas = uniform(t0, law, m);
    let before = gas.clone();
    gas.step(dt).unwrap();
    let extent = gas.heat_released() / law.heat;
    // In a sealed homogeneous gas, T rises linearly in reaction extent x.
    // Independently integrate dt/dx by midpoint quadrature to test feedback.
    let count = 8192;
    let dx = extent / count as f64;
    let elapsed = (0..count)
        .map(|i| {
            let x = dx * (i as f64 + 0.5);
            let temperature = t0 + 0.4 * law.heat * x / law.gas_constant;
            let rate = law.rate_constant * (-law.activation_temperature / temperature).exp();
            dx / (rate * (m.fuel - x) * (m.oxidizer - law.oxidizer_ratio * x))
        })
        .sum::<f64>();
    eprintln!("integrated reaction time error = {:.3e}", elapsed / dt - 1.);
    near(elapsed / dt, 1., 2e-5);
    check_budget(&gas, &before, law);
    let mut cold = uniform(300., law, m);
    cold.step(dt).unwrap();
    assert!(cold.heat_released() > 0. && cold.heat_released() < 1e-3 * gas.heat_released());
}

#[test]
fn all_species_follow_periodic_mass_flux_in_both_directions() {
    let law = FiniteRate {
        activation_temperature: 1e8,
        ..Default::default()
    };
    for speed in [-100., 100.] {
        let mut gas = Gas::from_fn([5, 1, 1], [1.; 3], 1.4, [Boundary::Periodic; 3], |_| Cell {
            density: 1.,
            velocity: [speed, 0., 0.],
            pressure: 1e5,
        })
        .unwrap()
        .with_finite_rate(law, |[i, _, _]| match i {
            0 => mixture(0.4, 0.3, 0.2),
            2 => mixture(0.2, 0.2, 0.6),
            _ => Species::default(),
        })
        .unwrap();
        let before = gas.clone();
        let dt = 0.0001;
        assert_eq!(gas.step(dt).unwrap(), 1);
        let into = gas.species_density(if speed > 0. { 1 } else { 4 }).unwrap();
        let cfl = speed.abs() * dt * 5.;
        near(into.fuel, cfl * 0.4, 1e-15);
        near(into.oxidizer, cfl * 0.3, 1e-15);
        near(into.products, cfl * 0.2, 1e-15);
        assert_eq!(gas.heat_released(), 0.);
        check_budget(&gas, &before, law);
    }
}

#[test]
fn open_boundary_advects_chemical_energy_without_counting_heat() {
    let law = FiniteRate {
        activation_temperature: 1e8,
        ..Default::default()
    };
    let mut gas = Gas::from_fn([5, 1, 1], [1.; 3], 1.4, [Boundary::Open; 3], |_| Cell {
        density: 1.,
        velocity: [100., 0., 0.],
        pressure: 1e5,
    })
    .unwrap()
    .with_finite_rate(law, |[i, _, _]| {
        if i == 4 {
            mixture(0.4, 0.4, 0.2)
        } else {
            Species::default()
        }
    })
    .unwrap();
    let before = gas.total_energy();
    let dt = 0.0001;
    gas.step(dt).unwrap();
    let remaining = 0.2 - 100. * dt;
    let masses = gas.species_masses().unwrap();
    near(masses.fuel, 0.4 * remaining, 1e-15);
    near(masses.oxidizer, 0.4 * remaining, 1e-15);
    near(masses.products, 0.2 * remaining, 1e-15);
    near(
        before - gas.total_energy(),
        0.4 * 100. * dt * law.heat,
        1e-8,
    );
    assert_eq!(gas.heat_released(), 0.);
}

#[test]
fn sealed_three_dimensional_blast_conserves_energy_with_mixed_species() {
    let law = FiniteRate {
        oxidizer_ratio: 1.5,
        ..Default::default()
    };
    let mut gas = Gas::averaged_blast(12, 8.)
        .unwrap()
        .with_finite_rate(law, |[x, y, z]| {
            if x + y + z < 16 {
                mixture(0.2, 0.6, 0.2)
            } else {
                mixture(0.5, 0.15, 0.05)
            }
        })
        .unwrap();
    let before = gas.clone();
    assert!(gas.step(0.0003).unwrap() > 5);
    assert!(gas.heat_released() > 1.);
    check_budget(&gas, &before, law);
}

#[test]
fn full_mixture_accepts_only_roundoff_in_the_sum() {
    let fresh = Gas::from_fn([2, 1, 1], [1.; 3], 1.4, [Boundary::Wall; 3], |_| {
        Cell::still(1., 1e5)
    })
    .unwrap();
    let law = FiniteRate::default();
    for m in [mixture(0.33, 0.56, 0.11), mixture(0.11, 0.56, 0.33)] {
        let gas = fresh.clone().with_finite_rate(law, |_| m).unwrap();
        let mass = gas.species_masses().unwrap();
        near(mass.fuel + mass.oxidizer + mass.products, 1., f64::EPSILON);
        near(mass.fuel, m.fuel, f64::EPSILON);
        near(mass.oxidizer, m.oxidizer, f64::EPSILON);
        near(mass.products, m.products, f64::EPSILON);
    }
    for m in [
        mixture(1. + f64::EPSILON, 0., 0.),
        mixture(0., -f64::EPSILON, 1.),
        mixture(0.33, 0.56, 0.11 + 1e-12),
    ] {
        assert!(fresh.clone().with_finite_rate(law, |_| m).is_err());
    }
}

#[test]
fn invalid_compositions_and_laws_are_rejected_and_failures_are_atomic() {
    let fresh = Gas::averaged_blast(8, 2.).unwrap();
    let law = FiniteRate::default();
    let m = mixture(0.4, 0.4, 0.);
    assert!(fresh.species_masses().is_none());
    for bad in [
        mixture(0.5, 0.5, 0.1),
        mixture(-0.1, 0.2, 0.3),
        mixture(0., f64::NAN, 0.),
        mixture(0., 0., f64::INFINITY),
    ] {
        assert!(fresh.clone().with_finite_rate(law, |_| bad).is_err());
    }
    for bad in [
        FiniteRate {
            activation_temperature: -1.,
            ..law
        },
        FiniteRate {
            activation_temperature: f64::NAN,
            ..law
        },
        FiniteRate {
            rate_constant: 0.,
            ..law
        },
        FiniteRate {
            gas_constant: -1.,
            ..law
        },
        FiniteRate {
            oxidizer_ratio: f64::INFINITY,
            ..law
        },
        FiniteRate { heat: 0., ..law },
    ] {
        assert!(fresh.clone().with_finite_rate(bad, |_| m).is_err());
    }
    let mut gas = fresh.with_finite_rate(law, |_| m).unwrap();
    assert!(gas.clone().with_finite_rate(law, |_| m).is_err());
    assert_eq!(gas.species_density(512), None);
    gas.step(1e-5).unwrap();
    let before = gas.clone();
    for dt in [-1., f64::NAN, 1e6] {
        assert!(gas.step(dt).is_err());
        assert_eq!(gas.time(), before.time());
        assert_eq!(gas.total_energy(), before.total_energy());
        assert_eq!(gas.heat_released(), before.heat_released());
        assert_eq!(gas.species_masses(), before.species_masses());
    }
}
