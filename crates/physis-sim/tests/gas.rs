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
