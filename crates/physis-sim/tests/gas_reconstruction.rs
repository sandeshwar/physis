use physis_sim::gas::{Boundary, Cell, Gas};
use std::f64::consts::TAU;

fn advected_density(n: usize, linear: bool) -> f64 {
    let mut g = Gas::from_fn([n, 1, 1], [1.; 3], 1.4, [Boundary::Periodic; 3], |x| Cell {
        density: 1. + 0.2 * (TAU * x[0]).cos(),
        pressure: 1.,
        velocity: [1., 0., 0.],
    })
    .unwrap();
    if linear {
        g = g.with_muscl().unwrap();
    }
    let totals = g.totals();
    g.step(0.25).unwrap();
    for (u, v) in g.totals().into_iter().zip(totals) {
        assert!((u - v).abs() < 1e-12);
    }
    g.cells()
        .enumerate()
        .map(|(i, c)| {
            let x = (i as f64 + 0.5) / n as f64;
            ((1. + 0.2 * (TAU * (x - 0.25)).cos()) - c.density).abs()
        })
        .sum::<f64>()
        / n as f64
}

#[test]
fn higher_order_contact_converges_faster_than_constant_flux() {
    let base = advected_density(64, false);
    let errors = [32, 64, 128].map(|n| advected_density(n, true));
    eprintln!("mean density errors, constant 64: {base}, linear: {errors:?}");
    assert!(errors[1] < 0.2 * base);
    assert!(errors.windows(2).all(|w| w[1] < w[0] * 0.35));
}

#[test]
fn shock_and_viscous_blast_keep_positive_states() {
    let mut g = Gas::averaged_blast(10, 30.)
        .unwrap()
        .with_viscosity(0.001, 0.15)
        .unwrap()
        .with_muscl()
        .unwrap();
    let initial = g.totals();
    g.step(0.0003).unwrap();
    for a in [0, 4] {
        assert!((g.totals()[a] / initial[a] - 1.).abs() < 1e-12);
    }
    assert!(g.cells().all(|q| q.pressure > 0. && q.density > 0.));
    assert!(g.with_muscl().is_err());
}

#[test]
fn sod_pressure_and_contact_agree_with_exact_solution() {
    let mut g = Gas::from_fn(
        [160, 1, 1],
        [1.; 3],
        1.4,
        [Boundary::Open; 3],
        |[x, _, _]| {
            if x < 0.5 {
                Cell::still(1., 1.)
            } else {
                Cell::still(0.125, 0.1)
            }
        },
    )
    .unwrap()
    .with_muscl()
    .unwrap();
    g.step(0.2).unwrap();
    for (i, c) in g.cells().enumerate() {
        let xi = ((i as f64 + 0.5) / 160. - 0.5) / 0.2;
        if (0.15..0.65).contains(&xi) || (1.2..1.5).contains(&xi) {
            let rho = if xi < 0.93 { 0.42631943 } else { 0.26557371 };
            assert!((c.density - rho).abs() < 0.01);
            assert!((c.pressure - 0.30313018).abs() < 0.006);
        }
    }
}
