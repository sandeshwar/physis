use physis_sim::orbit::{AU, Body, DAY, G, System};
use std::f64::consts::TAU;

fn separation(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

// Unit semimajor axis and total GM=1 give period 2π. The orbit is
// inclined to test all three acceleration components.
fn binary(e: f64) -> System {
    let make = |name, sign: f64| {
        let speed = 0.5 * sign * ((1. + e) / (1. - e)).sqrt();
        Body::new(
            name,
            0.5 / G,
            0.01,
            [0.5 * sign * (1. - e), 0., 0.],
            [0., 0.8 * speed, 0.6 * speed],
        )
    };
    System::new(vec![make("A", 1.), make("B", -1.)]).unwrap()
}

#[test]
fn elliptic_kepler_orbit_returns_to_periapsis_at_fourth_order() {
    let error = |steps| {
        let mut pair = binary(0.4);
        let initial = pair.bodies()[0].position;
        for _ in 0..steps {
            pair.step(TAU / steps as f64).unwrap();
        }
        separation(initial, pair.bodies()[0].position)
    };
    let (coarse, fine) = (error(256), error(512));
    let ratio = coarse / fine;
    assert!((15.5..16.5).contains(&ratio), "{coarse} / {fine} = {ratio}");
    assert!(fine < 1e-6, "{fine}");
}

#[test]
fn circular_binary_preserves_invariants_over_a_hundred_orbits() {
    let mut pair = binary(0.);
    let init = pair.diagnostics();
    let mut worst = 0.0_f64;
    for _ in 0..12800 {
        pair.step(TAU / 128.).unwrap();
        worst = worst.max((pair.diagnostics().energy / init.energy - 1.).abs());
    }
    let end = pair.diagnostics();
    assert!(worst < 1e-9, "{worst}");
    assert_eq!(end.center_of_mass, [0.; 3]);
    assert_eq!(end.momentum, [0.; 3]);
    assert!(separation(init.angular_momentum, end.angular_momentum) / init.mass < 1e-12);
    assert!(separation(pair.bodies()[0].position, [0.5, 0., 0.]) < 0.005);
    assert_eq!(pair.time(), 100. * TAU);
}

#[test]
fn inclined_solar_system_gravity_and_radiative_benchmarks() {
    let mut s = System::sun_earth_moon();
    let init = s.diagnostics();
    assert!((s.bodies()[0].effective_temperature().unwrap() - 5772.).abs() < 1.);
    assert!((s.flux(1).unwrap() - 1361.).abs() < 1.);
    assert!((s.equilibrium_temperature(1).unwrap() - 254.6).abs() < 0.2);
    assert!((s.bodies()[1].surface_gravity().unwrap() - 9.82).abs() < 0.01);
    assert!(s.flux(3).is_err());
    assert!(s.equilibrium_temperature(3).is_err());
    let mut peak = 0.0_f64;
    for _ in 0..1461 {
        s.step(DAY / 4.).unwrap();
        let b = s.bodies();
        assert!((0.999..1.001).contains(&(separation(b[1].position, b[0].position) / AU)));
        assert!((370e6..400e6).contains(&separation(b[1].position, b[2].position)));
        peak = peak.max((s.diagnostics().energy / init.energy - 1.).abs());
    }
    assert!(peak < 1e-9, "{peak}");
    assert_eq!(s.diagnostics().mergers, 0);
    assert!(separation(s.diagnostics().center_of_mass, [0.; 3]) < 1e-5);
}

#[test]
fn multiple_stars_add_flux_and_temperature_obeys_inverse_square_heating() {
    let mut star = Body::new("A", 1e30, 7e8, [-AU, 0., 0.], [0.; 3]);
    star.set_effective_temperature(6000.).unwrap();
    assert!((star.effective_temperature().unwrap() - 6000.).abs() < 1e-10);
    let old = star.luminosity;
    assert!(star.set_effective_temperature(-1.).is_err());
    assert!(star.set_effective_temperature(f64::MAX).is_err());
    assert_eq!(old, star.luminosity);
    let mut second = star.clone();
    second.position[0] = 2. * AU;
    let mut planet = Body::new("P", 1e24, 6e6, [0.; 3], [0.; 3]);
    let single = System::new(vec![planet.clone(), star.clone()]).unwrap();
    let double = System::new(vec![planet.clone(), star.clone(), second]).unwrap();
    assert!((double.flux(0).unwrap() / single.flux(0).unwrap() - 1.25).abs() < 1e-14);
    let ratio =
        double.equilibrium_temperature(0).unwrap() / single.equilibrium_temperature(0).unwrap();
    assert!((ratio.powi(4) - 1.25).abs() < 1e-13);
    planet.albedo = 1.;
    assert_eq!(
        System::new(vec![planet, star])
            .unwrap()
            .equilibrium_temperature(0)
            .unwrap(),
        0.
    );
}

#[test]
fn swept_oblique_impact_conserves_momentum_including_spin() {
    let mut a = Body::new("A", 3., 0.5, [-100., 0.25, 0.], [1000., 0., 0.]);
    a.spin = [2., 3., 4.];
    a.luminosity = 4.;
    let mut b = Body::new("B", 2., 0.5, [100., -0.25, 0.], [-1000., 0., 0.]);
    b.luminosity = 3.;
    let mut system = System::new(vec![a, b]).unwrap();
    let before = system.diagnostics();
    system.step(0.2).unwrap();
    let after = system.diagnostics();
    assert_eq!(after.mergers, 1);
    assert_eq!(system.bodies().len(), 1);
    let merged = &system.bodies()[0];
    assert_eq!(merged.name, "A+B");
    assert_eq!(merged.mass, 5.);
    assert_eq!(merged.luminosity, 7.);
    assert!((merged.radius.powi(3) - 0.25).abs() < 1e-14);
    assert!(separation(after.momentum, before.momentum) < 1e-10);
    assert!(separation(after.angular_momentum, before.angular_momentum) < 1e-9);
    assert!(after.energy < before.energy);
    assert!(separation(after.center_of_mass, [20., 0.05, 0.]) < 1e-10);
}

#[test]
fn grazing_flyby_and_initial_chain_merge_are_distinct() {
    let body = |x, y, v| Body::new("x", 1., 0.5, [x, y, 0.], [v, 0., 0.]);
    let mut fly = System::new(vec![body(-100., 1.01, 500.), body(100., 0., -500.)]).unwrap();
    fly.step(0.4).unwrap();
    assert_eq!(fly.bodies().len(), 2);
    assert!(fly.bodies()[0].position[0] > 99.);
    let chain = System::new(vec![body(0., 0., 0.), body(0., 0., 0.), body(1.1, 0., 0.)]).unwrap();
    assert_eq!(chain.diagnostics().mergers, 2);
    assert_eq!(chain.bodies()[0].mass, 3.);
}

#[test]
fn invalid_values_and_unresolvable_steps_are_atomic() {
    assert!(System::new(vec![]).is_err());
    for x in [f64::NAN, f64::INFINITY, -1., 0.] {
        assert!(System::new(vec![Body::new("bad", x, 1., [0.; 3], [0.; 3])]).is_err());
    }
    let mut s = binary(0.);
    let before = s.bodies().to_vec();
    for dt in [0., -1., f64::NAN, f64::INFINITY, 1e40] {
        assert!(s.step(dt).is_err());
        assert_eq!(s.time(), 0.);
        assert_eq!(s.bodies(), before);
    }
    s.step(0.01).unwrap();
    assert_eq!(s.time(), 0.01);
}
