use physis_sim::truss::{Bar, Fatigue, Node, Plasticity, Softening, Truss};

const ZERO: [f64; 3] = [0.; 3];

fn node(x: f64) -> Node {
    Node {
        position: [x, 0., 0.],
        velocity: ZERO,
        fixed: [true; 3],
        payload: 0.,
    }
}

fn bar() -> Bar {
    Bar {
        ends: [0, 1],
        area: 2.,
        young: 1024.,
        density: 4.,
        plasticity: None,
        fatigue: None,
    }
}

fn impose(model: &mut Truss, x: f64) -> usize {
    model
        .step_prescribed(0.001, &[ZERO; 2], &[ZERO, [x, 0., 0.]])
        .unwrap()
}

fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 2e-11 * (1. + y.abs()), "{x} vs {y}");
}

#[test]
fn rotations_are_stress_free_and_axial_reactions_follow_the_bar() {
    let mut model = Truss::new(vec![node(0.), node(5.)], vec![bar()]).unwrap();
    model
        .step_prescribed(0.1, &[ZERO; 2], &[[1., 2., 3.], [1., 5., 7.]])
        .unwrap();
    assert_eq!(model.states()[0].stress, 0.);
    model
        .step_prescribed(0.1, &[ZERO; 2], &[[1., 2., 3.], [1., 5.3, 7.4]])
        .unwrap();
    let n = 0.1 * bar().young * bar().area;
    for (k, expected) in [0., 0.6 * n, 0.8 * n].into_iter().enumerate() {
        close(model.internal_forces()[0][k], expected);
        close(model.internal_forces()[1][k], -expected);
    }
    assert_eq!(model.masses(), &[20., 20.]);
}

#[test]
fn plastic_loading_unloading_and_reverse_yield_match_closed_form() {
    let law = Plasticity {
        yield_stress: 8.,
        hardening: 256.,
        fracture: None,
    };
    let mut model = Truss::new(
        vec![node(0.), node(1.)],
        vec![Bar {
            plasticity: Some(law),
            ..bar()
        }],
    )
    .unwrap();
    let eps = 0.02;
    impose(&mut model, 1. + eps);
    let plastic = (bar().young * eps - law.yield_stress) / (bar().young + law.hardening);
    let peak = law.yield_stress + law.hardening * plastic;
    close(model.states()[0].stress, peak);
    close(model.states()[0].plastic_strain, plastic);
    impose(&mut model, 1. + plastic);
    close(model.states()[0].stress, 0.);
    impose(&mut model, 1. - eps);
    let delta = (bar().young * (eps + plastic) - peak) / (bar().young + law.hardening);
    let state = model.states()[0];
    close(state.stress, -(peak + law.hardening * delta));
    close(state.plastic_strain, plastic - delta);
    close(state.accumulated_plastic_strain, plastic + delta);
}

#[test]
fn post_peak_work_per_area_is_independent_of_element_length() {
    let law = Plasticity {
        yield_stress: 8.,
        hardening: 0.,
        fracture: Some(Softening {
            onset_strain: 0.015625,
            opening: 0.03125,
        }),
    };
    let s = law.fracture.unwrap();
    for l in [0.5, 1., 2.] {
        let mut model = Truss::new(
            vec![node(0.), node(l)],
            vec![Bar {
                plasticity: Some(law),
                ..bar()
            }],
        )
        .unwrap();
        let x = l * (1. + law.yield_stress / bar().young + s.onset_strain);
        impose(&mut model, x);
        close(model.states()[0].damage, 0.);
        let mut work = 0.;
        let mut failures = 0;
        for i in 1..=32 {
            let start = model.states()[0];
            failures += impose(&mut model, x + s.opening * i as f64 / 32.);
            let end = model.states()[0];
            assert!(end.damage > start.damage);
            work += (start.stress + end.stress) * 0.5 * s.opening / 32.;
        }
        close(work, 0.5 * law.yield_stress * s.opening);
        assert_eq!(failures, 1);
        assert!(model.states()[0].broken());
        assert_eq!(impose(&mut model, l), 0);
        assert_eq!(model.internal_forces(), &[ZERO; 2]);
        close(model.masses().iter().sum(), l * bar().area * bar().density);
    }
}

#[test]
fn fatigue_depends_on_stress_reversals_not_step_count() {
    let f = Fatigue {
        reference_amplitude: 16.,
        reference_cycles: 4.,
        exponent: 3.,
    };
    for n in [1, 4, 64] {
        let mut model = Truss::new(
            vec![node(0.), node(1.)],
            vec![Bar {
                fatigue: Some(f),
                ..bar()
            }],
        )
        .unwrap();
        let delta = f.reference_amplitude / bar().young;
        impose(&mut model, 1. + delta);
        // Initial zero-to-peak ramp is half a cycle at half amplitude.
        let initial = 0.5 * 0.5f64.powi(3) / f.reference_cycles;
        for _ in 0..10 {
            impose(&mut model, 1. + delta);
        }
        close(model.states()[0].damage, initial);
        let mut failures = 0;
        for half in 1..=8 {
            let sign = if half % 2 == 0 { -1. } else { 1. };
            for i in 1..=n {
                failures += impose(
                    &mut model,
                    1. + sign * delta * (1. - 2. * i as f64 / n as f64),
                );
            }
            let expected = (initial + 0.5 * half as f64 / f.reference_cycles).min(1.);
            close(model.states()[0].damage, expected);
            close(
                model.states()[0].stress,
                -sign * f.reference_amplitude * (1. - expected),
            );
        }
        assert_eq!(failures, 1);
    }
}

#[test]
fn failed_bar_redistributes_force_without_breaking_parallel_member() {
    let mut weak = bar();
    weak.plasticity = Some(Plasticity {
        yield_stress: 8.,
        hardening: 0.,
        fracture: Some(Softening {
            onset_strain: 0.,
            opening: 0.02,
        }),
    });
    let mut model = Truss::new(vec![node(0.), node(1.)], vec![weak, bar()]).unwrap();
    assert_eq!(impose(&mut model, 1.05), 1);
    assert!(model.states()[0].broken());
    assert!(!model.states()[1].broken());
    close(
        model.internal_forces()[0][0],
        bar().area * bar().young * 0.05,
    );
    assert_eq!(impose(&mut model, 1.01), 0);
    close(
        model.internal_forces()[0][0],
        bar().area * bar().young * 0.01,
    );
}

#[test]
fn free_bar_conserves_momentum_and_has_bounded_energy_error() {
    let mut nodes = vec![node(0.), node(1.)];
    for (i, n) in nodes.iter_mut().enumerate() {
        n.fixed = [false; 3];
        n.velocity = [0.1 - 0.2 * i as f64, 0.1, 0.2 * i as f64];
    }
    let mut model = Truss::new(nodes, vec![bar()]).unwrap();
    let dt = model.dt_limit() / 100.;
    for _ in 0..4000 {
        model.step(dt, &[ZERO; 2]).unwrap();
        let v = |i: usize| model.nodes()[i].velocity;
        for (k, p) in [0., 0.8, 0.8].into_iter().enumerate() {
            close(4. * (v(0)[k] + v(1)[k]), p);
        }
        let kinetic = 2. * (v(0).iter().chain(v(1).iter()).map(|x| x * x).sum::<f64>());
        let elastic = 0.5 * bar().young * bar().area * model.states()[0].strain.powi(2);
        assert!((kinetic + elastic - 0.16).abs() < 1e-5);
    }
}

fn axial_wave_error(n: usize) -> f64 {
    // One fixed end and one traction-free end. A sinusoidal velocity
    // launches the first standing mode with c = sqrt(E/rho).
    let c = (bar().young / bar().density).sqrt();
    let omega = std::f64::consts::FRAC_PI_2 * c;
    let mut nodes = vec![node(0.)];
    let mut bars = Vec::new();
    for i in 1..=n {
        let x = i as f64 / n as f64;
        let mut point = node(x);
        point.fixed[0] = false;
        point.velocity[0] = (std::f64::consts::FRAC_PI_2 * x).sin();
        nodes.push(point);
        bars.push(Bar {
            ends: [i - 1, i],
            ..bar()
        });
    }
    let mut model = Truss::new(nodes, bars).unwrap();
    let steps = 4 * n;
    let dt = 1. / (c * steps as f64);
    let loads = vec![ZERO; n + 1];
    for _ in 0..steps {
        model.step(dt, &loads).unwrap();
    }
    let u = model.nodes()[n].position[0] - 1.;
    (omega * u - 1.).abs()
}

#[test]
fn axial_wave_approaches_continuum_at_second_order() {
    let errors = [8, 16, 32, 64].map(axial_wave_error);
    for e in errors.windows(2) {
        assert!((3.9..4.1).contains(&(e[0] / e[1])), "{errors:?}");
    }
    assert!(errors[3] < 4e-5);
}

#[test]
fn invalid_input_and_failed_trial_leave_committed_state_intact() {
    let nodes = vec![node(0.), node(1.), node(2.)];
    let a = bar();
    let b = Bar { ends: [1, 2], ..a };
    for bad in [
        Bar { ends: [1, 1], ..a },
        Bar { ends: [1, 3], ..a },
        Bar { area: -1., ..a },
        Bar {
            density: f64::NAN,
            ..a
        },
        Bar { young: 0., ..a },
        Bar {
            fatigue: Some(Fatigue {
                reference_amplitude: 1.,
                reference_cycles: 0.,
                exponent: 1.,
            }),
            ..a
        },
    ] {
        assert!(Truss::new(nodes.clone(), vec![bad, b]).is_err());
    }
    let mut model = Truss::new(nodes, vec![a, b]).unwrap();
    assert!(
        model
            .step_prescribed(0.01, &[ZERO; 3], &[ZERO, [1.2, 0., 0.], [1.2, 0., 0.]])
            .is_err()
    );
    assert_eq!(model.states()[0].strain, 0.);
    assert_eq!(model.nodes()[1].position[0], 1.);
    assert!(model.step(0., &[ZERO; 3]).is_err());
    assert!(model.step(0.01, &[ZERO; 2]).is_err());
    assert!(model.step(0.01, &[[f64::NAN; 3]; 3]).is_err());
    model.step(0.01, &[ZERO; 3]).unwrap();
    assert_eq!(model.internal_forces(), &[ZERO; 3]);
}

#[test]
fn gravity_and_loads_respect_supports_and_lumped_mass() {
    let mut a = node(0.);
    let mut b = node(1.);
    a.fixed[2] = false;
    b.fixed[2] = false;
    a.payload = 4.;
    let mut model = Truss::new(vec![a, b], vec![bar()]).unwrap();
    assert_eq!(model.masses(), &[8., 4.]);
    assert!(model.step(1.01 * model.dt_limit(), &[ZERO; 2]).is_err());
    let loads = [[9., 0., -8. * 9.81], [0., 0., -4. * 9.81]];
    for _ in 0..100 {
        model.step(0.001, &loads).unwrap();
    }
    close(model.nodes()[0].position[0], 0.);
    close(model.nodes()[0].position[2], -0.5 * 9.81 * 0.1 * 0.1);
    close(model.nodes()[1].velocity[2], -0.981);
}
