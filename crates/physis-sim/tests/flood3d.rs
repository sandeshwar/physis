//! Reference and conservation checks for the 3D free-surface projection.
use physis_sim::flood3d::{Cell, Tank};

#[test]
fn still_water_reproduces_hydrostatic_pressure_over_a_step() {
    let h = 0.125;
    let mut tank = Tank::from_fn([8, 6, 10], h, |[x, _, z]| {
        if z >= 1. {
            Cell::Air
        } else if x < 0.5 && z < 0.5 {
            Cell::Solid
        } else {
            Cell::Water([0.; 3])
        }
    })
    .unwrap();
    let before = tank.particles().to_owned();
    let report = tank.step(0.2).unwrap();
    assert!(
        report.substeps > 1 && report.max_divergence < 1e-8,
        "{report:?}"
    );
    for m in 0..8 {
        let expected = 9806.65 * (1. - h * (m as f64 + 0.5));
        for j in 0..6 {
            for i in 0..8 {
                let p = tank.pressure([i, j, m]).unwrap();
                if i < 4 && m < 4 {
                    assert_eq!(p, 0.);
                } else {
                    assert!((p - expected).abs() < 1e-4, "{p} vs {expected}");
                }
            }
        }
    }
    assert_eq!(tank.pressure([1, 2, 9]), Some(0.));
    assert_eq!(tank.pressure([8, 0, 0]), None);
    for (p, q) in tank.particles().iter().zip(before) {
        for d in 0..3 {
            assert!(p.velocity[d].abs() < 1e-8);
            assert!((p.position[d] - q.position[d]).abs() < 1e-8);
        }
    }
}

#[test]
fn airborne_water_falls_under_gravity_and_keeps_horizontal_momentum() {
    let mut tank = Tank::from_fn([8; 3], 0.25, |x| {
        if x.iter().all(|v| (0.5..1.5).contains(v)) {
            Cell::Water([0.5, -0.2, 0.])
        } else {
            Cell::Air
        }
    })
    .unwrap();
    let before = tank.particles().to_owned();
    let mut err = [0.; 2];
    for (slot, n) in err.iter_mut().zip([4, 8]) {
        let mut t = tank.clone();
        for _ in 0..n {
            t.step(0.1 / n as f64).unwrap();
        }
        for (p, q) in t.particles().iter().zip(&before) {
            for (d, v) in [0.5, -0.2, -0.980665].into_iter().enumerate() {
                assert!((p.velocity[d] - v).abs() < 1e-10);
            }
            assert!((p.position[0] - q.position[0] - 0.05).abs() < 1e-10);
            *slot += (p.position[2] - q.position[2] + 0.04903325).abs() / before.len() as f64;
        }
    }
    assert!((err[0] / err[1] - 2.).abs() < 1e-8, "{err:?}");
    // A longer fall crosses several cell boundaries.
    let report = tank.step(0.2).unwrap();
    assert!(report.max_divergence < 1e-9, "{report:?}");
}

#[test]
fn dam_release_has_vertical_motion_and_bends_around_a_solid_pier() {
    let mut tank = Tank::from_fn([16, 8, 8], 0.25, |[x, y, z]| {
        if (2.0..2.5).contains(&x) && (0.75..1.25).contains(&y) {
            Cell::Solid
        } else if x < 1.5 && z < 1. {
            Cell::Water([0.; 3])
        } else {
            Cell::Air
        }
    })
    .unwrap();
    let mass = tank.mass();
    assert_eq!(mass, 3000.);
    let report = tank.step(0.5).unwrap();
    assert!(report.max_divergence < 1e-8, "{report:?}");
    assert_eq!(tank.mass(), mass);
    let mut mean_y = 0.;
    let mut vertical = false;
    let mut diverted = false;
    for p in tank.particles() {
        let [x, y, z] = p.position;
        assert!((0.0..4.).contains(&x) && (0.0..2.).contains(&y) && (0.0..2.).contains(&z));
        assert!(!(2.0..2.5).contains(&x) || !(0.75..1.25).contains(&y));
        mean_y += y / tank.particles().len() as f64;
        vertical |= p.velocity[2].abs() > 0.2;
        diverted |= x > 2. && p.velocity[1].abs() > 0.1;
    }
    assert!(vertical && diverted);
    assert!((mean_y - 1.).abs() < 1e-9, "{mean_y}");
}

#[test]
fn bad_inputs_and_failed_steps_are_atomic() {
    assert!(Tank::from_fn([usize::MAX, 2, 2], 1., |_| Cell::Air).is_err());
    assert!(Tank::from_fn([256; 3], 1., |_| Cell::Air).is_err());
    assert!(Tank::from_fn([1; 3], 1., |_| Cell::Air).is_err());
    assert!(Tank::from_fn([2; 3], f64::NAN, |_| Cell::Solid).is_err());
    assert!(Tank::from_fn([2; 3], 1., |_| Cell::Water([f64::NAN; 3])).is_err());
    let mut tank = Tank::from_fn([2; 3], 1., |_| Cell::Water([0.; 3])).unwrap();
    tank.step(0.05).unwrap();
    let before = tank.particles().to_owned();
    let p = tank.pressure([0; 3]);
    for dt in [0., -1., f64::INFINITY, 1e8] {
        assert!(tank.step(dt).is_err());
        assert_eq!(before, tank.particles());
        assert_eq!(p, tank.pressure([0; 3]));
        assert_eq!(tank.time(), 0.05);
    }
}

// Instantaneous release of a unit square reservoir. At t=0+, incompressibility
// requires harmonic pressure with dp/dz=-rho*g on the bed, zero pressure
// on top and at the open gate x=1, and dp/dx=0 at x=0. Separation of
// variables with lambda=(n+1/2)pi gives this independent reference.
#[test]
fn nonhydrostatic_gate_pressure_converges_to_laplace_solution() {
    let mut errors = Vec::new();
    for n in [8, 16, 32] {
        let h = 1. / n as f64;
        let mut tank = Tank::from_fn([n + 1, 2, n + 1], h, |[x, _, z]| {
            if x < 1. && z < 1. {
                Cell::Water([0.; 3])
            } else {
                Cell::Air
            }
        })
        .unwrap();
        assert_eq!(tank.step(0.0001).unwrap().substeps, 1);
        let mut error = 0.;
        for k in n / 4..n {
            let z = (k as f64 + 0.5) * h;
            for i in 0..n {
                let x = (i as f64 + 0.5) * h;
                let head: f64 = (0..48)
                    .map(|m| {
                        let lambda = (m as f64 + 0.5) * std::f64::consts::PI;
                        2. * (-1_f64).powi(m) * (lambda * x).cos() * (lambda * (1. - z)).sinh()
                            / (lambda * lambda * lambda.cosh())
                    })
                    .sum();
                error += (tank.pressure([i, 0, k]).unwrap() / 9806.65 - head).abs() * h * h / 0.75;
            }
        }
        errors.push(error);
    }
    eprintln!("mean pressure head error (m) for 8, 16, 32 cells per metre: {errors:?}");
    assert!(errors.windows(2).all(|e| e[1] < 0.3 * e[0]));
    assert!(errors[2] < 0.0002);
}

#[test]
fn exact_cfl_multiple_does_not_trigger_an_extra_damping_step() {
    // With h=g and a still lake the gravity CFL bound is exactly 0.35 s.
    let mut tank = Tank::from_fn([1, 1, 2], 9.80665, |[_, _, z]| {
        if z < 9.80665 {
            Cell::Water([0.; 3])
        } else {
            Cell::Air
        }
    })
    .unwrap();
    let report = tank.step(7.).unwrap();
    assert_eq!(report.substeps, 20);
    assert!((tank.pressure([0; 3]).unwrap() - 500. * 9.80665 * 9.80665).abs() < 1e-8);
}
