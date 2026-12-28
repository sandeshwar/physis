use physis_sim::seismic::{Building, Record, Storey};
use std::f64::consts::{PI, TAU};

const FLOOR: Storey = Storey {
    mass: 1000.,
    height: 3.,
    stiffness: 100000.,
};

fn near(a: f64, b: f64, abs_error: f64) {
    assert!(
        (a - b).abs() <= abs_error,
        "{a} expected {b} within {abs_error}"
    );
}

#[test]
fn sampled_records_interpolate_and_zero_pad() {
    let record = Record::new(0.25, vec![0.5, -1., 1., 0.2]).unwrap();
    near(record.acceleration(-1.), 0., 0.);
    near(record.acceleration(0.), 0.5, 0.);
    near(record.acceleration(0.125), -0.25, 0.);
    near(record.acceleration(0.375), 0., 0.);
    near(record.acceleration(0.75), 0.2, 0.);
    near(record.acceleration(0.8), 0., 0.);
    assert!(record.acceleration(f64::NAN).is_nan());
    let pulse = Record::ricker(0.005, 2., 4.).unwrap();
    near(pulse.duration(), 2., 1e-14);
    near(pulse.acceleration(1.), 4., 1e-14);
    let mut velocity = 0.;
    let mut displacement = 0.;
    for i in 0..=400 {
        velocity += 0.005 * pulse.acceleration(i as f64 * 0.005);
        displacement += 0.005 * velocity;
    }
    near(velocity, 0., 1e-12);
    near(displacement, 0., 1e-12);
}

#[test]
fn fundamental_period_matches_closed_form_uniform_buildings() {
    for n in [1, 2, 4, 10, 40, 100, 1024] {
        let model = Building::new(&vec![FLOOR; n], 0., 0.05).unwrap();
        let omega = 20. * (PI / (4 * n + 2) as f64).sin();
        near(model.period() * omega / TAU, 1., 1e-9);
    }
}

#[test]
fn newmark_converges_quadratically_to_damped_step_response_with_gravity() {
    let gravity = 9.81;
    let damping = 0.05;
    let mut previous = f64::INFINITY;
    for steps in [40, 80, 160, 320] {
        let mut model = Building::new(&[FLOOR], gravity, damping).unwrap();
        let omega = (FLOOR.stiffness / FLOOR.mass - gravity / FLOOR.height).sqrt();
        let wd = omega * (1. - damping * damping).sqrt();
        near(model.period(), TAU / omega, 1e-14);
        let ground = 2.;
        model.set_ground_acceleration(ground).unwrap();
        near(model.accelerations()[0], -ground, 0.);
        let time = 0.45;
        for _ in 0..steps {
            model.step(time / steps as f64, ground).unwrap();
        }
        let exact = -ground / omega.powi(2)
            * (1.
                - (-damping * omega * time).exp()
                    * ((wd * time).cos() + damping * omega / wd * (wd * time).sin()));
        let error = (model.displacements()[0] - exact).abs();
        eprintln!("{steps} steps, absolute error {error:e} m");
        assert!(previous / error > 3.9);
        previous = error;
        near(
            model.drifts()[0],
            model.displacements()[0] / FLOOR.height,
            1e-14,
        );
    }
    assert!(previous < 1.3e-6);
}

#[test]
fn both_floors_match_modal_superposition() {
    let mut model = Building::new(&[FLOOR; 2], 0., 0.).unwrap();
    model.set_ground_acceleration(1.).unwrap();
    for _ in 0..4000 {
        model.step(0.00025, 1.).unwrap();
    }
    let mut exact = [0.; 2];
    for sign in [-1., 1.] {
        let lambda = (3. + sign * 5_f64.sqrt()) / 2.;
        let mode = [1., 2. - lambda];
        let participation = (1. + mode[1]) / (1. + mode[1].powi(2));
        for i in 0..2 {
            exact[i] -=
                mode[i] * participation * (1. - (10. * lambda.sqrt()).cos()) / (100. * lambda);
        }
    }
    for (x, reference) in model.displacements().iter().zip(exact) {
        near(*x, reference, 2e-8);
    }
}

#[test]
fn varying_steps_conserve_work_and_balance_absolute_inertial_forces() {
    let mut floors = [FLOOR; 6];
    for (i, s) in floors.iter_mut().enumerate() {
        s.mass *= 1. + 0.1 * i as f64;
        s.stiffness *= 1. + 0.08 * i as f64;
    }
    let record = Record::ricker(0.0025, 1.25, 4.).unwrap();
    for damping in [0., 0.05] {
        let mut model = Building::new(&floors, 9.81, damping).unwrap();
        model
            .set_ground_acceleration(record.acceleration(0.))
            .unwrap();
        let mut time = 0.;
        let mut previous = 0.;
        let mut at_end = None;
        for i in 0..2000 {
            let dt = if i % 3 == 0 { 0.002 } else { 0.005 };
            time += dt;
            let a = record.acceleration(time);
            model.step(dt, a).unwrap();
            let total: f64 = floors
                .iter()
                .zip(model.accelerations())
                .map(|(s, x)| s.mass * (x + a))
                .sum();
            near(model.base_shear(), total, 1e-8);
            assert!(model.dissipated_energy() >= previous);
            previous = model.dissipated_energy();
            near(model.energy() + previous, model.input_work(), 1e-8);
            if time > record.duration() {
                at_end.get_or_insert(model.energy());
            }
        }
        if damping == 0. {
            near(model.energy(), at_end.unwrap(), 1e-8);
        } else {
            assert!(model.energy() < 0.5 * at_end.unwrap());
        }
    }
}

#[test]
fn invalid_ground_or_unstable_building_fails_without_corrupting_next_step() {
    assert!(Record::new(0., vec![0., 1.]).is_err());
    assert!(Record::new(0.01, vec![0.]).is_err());
    assert!(Record::new(0.01, vec![0., f64::NAN]).is_err());
    assert!(Record::ricker(0.1, 2., 1.).is_err());
    assert!(Building::new(&[], 9.81, 0.05).is_err());
    assert!(Building::new(&[FLOOR], 9.81, -0.1).is_err());
    assert!(Building::new(&[FLOOR; 31], 9.81, 0.05).is_err());
    assert!(Building::new(&[Storey { mass: 0., ..FLOOR }], 9.81, 0.05).is_err());
    let mut model = Building::new(&[FLOOR; 3], 9.81, 0.05).unwrap();
    model.step(0.01, 1.).unwrap();
    let mut clean = model.clone();
    assert!(model.step(0.01, f64::NAN).is_err());
    assert!(model.step(f64::MAX, 1.).is_err());
    assert!(model.step(0.01, f64::MAX).is_err());
    assert!(model.step(-0.01, 1.).is_err());
    assert!(model.set_ground_acceleration(f64::NAN).is_err());
    model.step(0.01, -1.).unwrap();
    clean.step(0.01, -1.).unwrap();
    assert_eq!(model.displacements(), clean.displacements());
    assert_eq!(model.velocities(), clean.velocities());
    assert_eq!(model.base_shear(), clean.base_shear());
}

#[test]
fn coast_tower_peaks_converge_under_subcycling() {
    let pulse = Record::ricker(0.01, 1.25, 2.5).unwrap();
    let run = |steps: usize| {
        let mut tower = Building::new(
            &[Storey {
                mass: 120000.,
                height: 3.5,
                stiffness: 170e6,
            }; 8],
            9.82,
            0.05,
        )
        .unwrap();
        tower
            .set_ground_acceleration(pulse.acceleration(0.))
            .unwrap();
        let dt = 1. / steps as f64;
        let mut peaks = [0_f64; 2];
        for i in 1..=6 * steps {
            tower.step(dt, pulse.acceleration(i as f64 * dt)).unwrap();
            peaks[0] = peaks[0].max(tower.displacements()[7].abs());
            peaks[1] = tower.drifts().iter().fold(peaks[1], |p, d| p.max(d.abs()));
        }
        peaks
    };
    let direct = run(100);
    let refined = run(1000);
    eprintln!("coast tower at 100 Hz {direct:?}, at 1000 Hz {refined:?}");
    for (a, b) in direct.into_iter().zip(refined) {
        assert!((a / b - 1.).abs() < 0.005);
    }
}
