//! Euler validation against the exact Sod solution and conservation laws.
use physis_sim::gas::{Boundary, Cell, Gas};

fn sod(n: usize) -> f64 {
    let mut gas = Gas::from_fn([n, 1, 1], [1.; 3], 1.4, [Boundary::Open; 3], |[x, _, _]| {
        if x < 0.5 {
            Cell::still(1., 1.)
        } else {
            Cell::still(0.125, 0.1)
        }
    })
    .unwrap();
    gas.step(0.2).unwrap();
    let mut err = 0.;
    // Exact ideal-gas Riemann solution at t=0.2. Regions left to
    // right: undisturbed gas, fan, two star states and undisturbed gas.
    for (i, cell) in gas.cells().enumerate() {
        let xi = ((i as f64 + 0.5) / n as f64 - 0.5) / 0.2;
        let a = 1.4_f64.sqrt();
        let exact = if xi < -a {
            1.
        } else if xi < -0.07027281 {
            (5. / 6. - xi / (6. * a)).powi(5)
        } else if xi < 0.92745262 {
            0.42631943
        } else if xi < 1.75215573 {
            0.26557371
        } else {
            0.125
        };
        err += (cell.density - exact).abs();
        if (0.1..0.45).contains(&xi) {
            assert!((cell.pressure - 0.30313018).abs() < 0.015);
            assert!((cell.velocity[0] - 0.92745262).abs() < 0.03);
        }
    }
    err / n as f64
}

#[test]
fn shock_tube_converges_to_the_exact_density_profile() {
    let coarse = sod(100);
    let fine = sod(400);
    assert!(fine < 0.012 && fine < 0.65 * coarse, "{coarse} -> {fine}");
}

#[test]
fn closed_blast_conserves_mass_and_energy_and_sends_out_a_pressure_wave() {
    let n = 14;
    let mut gas = Gas::blast(n, 10.).unwrap();
    let start = gas.totals();
    assert!(gas.step(0.0004).unwrap() > 1);
    let end = gas.totals();
    for a in [0, 4] {
        assert!((end[a] / start[a] - 1.).abs() < 2e-13)
    }
    for p in &end[1..4] {
        assert!(p.abs() < 1e-10)
    }
    let at = |i, j, k| gas.cells().nth(i + n * (j + n * k)).unwrap();
    let front = at(10, 7, 7);
    assert!(front.pressure > 1.1e5 && front.velocity[0] > 0.);
    assert!((front.pressure - at(7, 10, 7).pressure).abs() < 1e-8);
    assert!((front.pressure - at(7, 7, 3).pressure).abs() < 1e-8);
}

#[test]
fn slip_line_stays_sharp_and_periodic_transport_conserves_momentum() {
    let mut gas = Gas::from_fn(
        [20, 3, 2],
        [1.; 3],
        1.4,
        [Boundary::Periodic; 3],
        |[x, _, _]| {
            let sign = if x < 0.5 { 1. } else { -1. };
            Cell {
                density: 1. + 0.5 * sign,
                pressure: 1.,
                velocity: [0., sign, 0.5],
            }
        },
    )
    .unwrap();
    let start: Vec<_> = gas.cells().collect();
    gas.step(0.4).unwrap();
    assert_eq!(gas.cells().collect::<Vec<_>>(), start);
    let mut gas = Gas::from_fn(
        [3, 7, 8],
        [1., 2., 3.],
        1.4,
        [Boundary::Periodic; 3],
        |[x, y, z]| Cell {
            velocity: [x, y, -z],
            density: x + 1.,
            pressure: 1. + y * z,
        },
    )
    .unwrap();
    let initial = gas.totals();
    gas.step(0.2).unwrap();
    for (u, v) in initial.into_iter().zip(gas.totals()) {
        assert!((u / v - 1.).abs() < 2e-13)
    }
}

#[test]
fn invalid_states_and_unresolvable_steps_are_rejected() {
    assert!(Gas::blast(8, f64::NAN).is_err());
    for shape in [[usize::MAX, 2, 3], [0, 12, 2], [1, 1, 1], [2, 3, 4]] {
        assert!(
            Gas::from_fn(shape, [1.; 3], 1.4, [Boundary::Wall; 3], |_| Cell::still(
                0., 1.
            ))
            .is_err()
        );
    }
    let mut gas = Gas::blast(8, 2.).unwrap();
    let before = gas.totals();
    for bad in [0., -1., f64::NAN, 1e50] {
        assert!(gas.step(bad).is_err());
        assert_eq!(gas.time(), 0.);
        assert_eq!(gas.totals(), before);
    }
}

fn reaction() -> physis_sim::gas::Combustion {
    physis_sim::gas::Combustion {
        gas_constant: 287.,
        ignition: 500.,
        burn_time: 0.0001,
        heat: 250_000.,
    }
}

#[test]
fn uniform_burning_matches_exact_exponential_and_conserves_mass() {
    let law = reaction();
    let mut gas = Gas::from_fn([5, 3, 2], [1.; 3], 1.4, [Boundary::Wall; 3], |_| {
        Cell::still(1., 2e5)
    })
    .unwrap()
    .with_combustion(law, |_| 0.25)
    .unwrap();
    let initial = gas.total_energy();
    gas.step(2. * law.burn_time).unwrap();
    let remaining = 0.25 * (-2f64).exp();
    let heat = (0.25 - remaining) * law.heat;
    for (&fuel, c) in gas.unburned_density().unwrap().iter().zip(gas.cells()) {
        assert!((fuel - remaining).abs() < 1e-13);
        assert!((c.pressure - (2e5 + 0.4 * heat)).abs() < 1e-7);
        assert_eq!(c.density, 1.);
    }
    assert!((gas.heat_released() / heat - 1.).abs() < 1e-13);
    assert!((gas.total_energy() / initial - 1.).abs() < 1e-13);
}

#[test]
fn reaction_near_ignition_is_resolved_independently_of_output_cadence() {
    let heat = |frames: u32| {
        let mut gas = Gas::blast(8, 1.73)
            .unwrap()
            .with_combustion(reaction(), |_| 1.)
            .unwrap();
        let before = gas.total_energy();
        for _ in 0..frames {
            gas.step(0.00002 / frames as f64).unwrap();
        }
        assert!((gas.total_energy() / before - 1.).abs() < 1e-13);
        assert!((gas.totals()[0] - 1.2).abs() < 1e-13);
        gas.heat_released()
    };
    let reference = heat(40);
    assert!(reference > 0.);
    for frames in [1, 2, 10] {
        let coarse = heat(frames);
        assert!(
            (coarse / reference - 1.).abs() < 0.01,
            "{coarse} vs {reference}"
        );
    }
}

#[test]
fn cold_fuel_advects_without_burning_or_leaking() {
    let mut gas = Gas::from_fn([40, 1, 1], [1.; 3], 1.4, [Boundary::Periodic; 3], |_| {
        Cell {
            density: 1.2,
            pressure: 1e5,
            velocity: [200., 0., 0.],
        }
    })
    .unwrap()
    .with_combustion(reaction(), |[x, _, _]| if x < 8 { 1. } else { 0. })
    .unwrap();
    let energy = gas.chemical_energy();
    gas.step(0.001).unwrap();
    assert!(gas.unburned_density().unwrap()[11] > 0.9);
    assert_eq!(gas.heat_released(), 0.);
    assert!((gas.chemical_energy() / energy - 1.).abs() < 1e-13);
}

#[test]
fn rejects_bad_reactions_and_rolls_back_failed_steps() {
    let gas = Gas::blast(8, 2.).unwrap();
    let mut bad = reaction();
    bad.burn_time = 0.;
    assert!(gas.clone().with_combustion(bad, |_| 1.).is_err());
    assert!(gas.clone().with_combustion(reaction(), |_| 1.01).is_err());
    let mut gas = gas.with_combustion(reaction(), |_| 0.5).unwrap();
    let before = gas.total_energy();
    assert!(gas.step(1e4).is_err());
    assert_eq!(gas.total_energy(), before);
    assert_eq!(gas.heat_released(), 0.);
    assert_eq!(gas.time(), 0.);
}

#[test]
fn sampling_does_not_change_dynamics_even_for_multiple_outputs_per_step() {
    use physis_sim::gas::{FiniteRate, Species};
    let inert = Gas::averaged_blast(8, 4.).unwrap();
    let reactive = inert
        .clone()
        .with_finite_rate(FiniteRate::default(), |_| Species {
            fuel: 0.35,
            oxidizer: 0.45,
            products: 0.,
        })
        .unwrap();
    for mut initial in [inert, reactive] {
        initial.step(1e-5).unwrap();
        let duration = 1e-4;
        let mut reference = initial.clone();
        let steps = reference.step(duration).unwrap();
        assert!(steps < 40);
        for intervals in [1, 40, 80] {
            let mut gas = initial.clone();
            let mut seen = 0;
            let actual = gas
                .step_sampled(duration, intervals, &mut |sample| {
                    let time = initial.time() + duration * (f64::from(seen) / f64::from(intervals));
                    assert!((time - sample.time()).abs() < 1e-18);
                    assert!((initial.total_energy() - sample.total_energy()).abs() < 1e-7);
                    seen += 1;
                    Ok(())
                })
                .unwrap();
            assert_eq!(seen, intervals + 1);
            assert_eq!(actual, steps);
            assert!(reference.cells().eq(gas.cells()));
            assert_eq!(reference.species_masses(), gas.species_masses());
            assert_eq!(reference.heat_released(), gas.heat_released());
        }
        let mut gas = initial.clone();
        let result = gas.step_sampled(duration, 2, &mut |sample| {
            if sample.time() > initial.time() {
                Err("write failed".into())
            } else {
                Ok(())
            }
        });
        assert_eq!(result.unwrap_err(), "write failed");
        assert!(initial.cells().eq(gas.cells()));
        assert_eq!(initial.time(), gas.time());
        assert_eq!(initial.species_masses(), gas.species_masses());
    }
}
