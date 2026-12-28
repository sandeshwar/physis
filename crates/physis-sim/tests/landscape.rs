use physis_sim::landscape::{Aircraft, Airflow, Controls, Terrain, Tree};

fn plane() -> (Aircraft, Airflow, Controls) {
    let p = Aircraft {
        position: [0., 50., 10.],
        velocity: [45., 0., 0.],
        mass: 1000.,
        wing_area: 16.,
        zero_lift_drag: 0.03,
        induced_drag: 0.05,
        max_lift: 1.4,
    };
    let air = Airflow {
        wind: [5., 0., 0.],
        density: 1.2,
        gravity: 9.81,
    };
    let q = 0.5 * 1.2 * 40. * 40. * 16.;
    let cl = 9810. / q;
    (
        p,
        air,
        Controls {
            bank: 0.,
            thrust: q * (0.03 + 0.05 * cl * cl),
            lift_coefficient: cl,
        },
    )
}

#[test]
fn terrain_agrees_with_rays_and_intercepts_fast_flight() {
    let ground = Terrain::new([3, 2], [2., 100.], vec![0., 20., 0., 0., 20., 0.]).unwrap();
    for i in 0..=20 {
        let x = i as f64 / 5.;
        let h = ground.elevation(x, 13.).unwrap();
        let ray = ground
            .mesh()
            .ray_hit([x, 13., 100.], [0., 0., -1.])
            .unwrap();
        assert!((ray.point[2] - h).abs() < 1e-12);
    }
    let (mut p, air, c) = plane();
    let (t, hit) = p.step(4. / 45., air, c, &ground).unwrap();
    assert!(hit && (t - 1. / 45.).abs() < 1e-14);
    assert!((p.position[0] - 1.).abs() < 1e-12);
    assert!(ground.elevation(4.1, 0.).is_none());
    assert!(Terrain::new([usize::MAX, 3], [1.; 2], vec![]).is_err());
}

#[test]
fn steady_flight_bank_and_wind_relative_forces() {
    let ground = Terrain::new([2, 2], [1000., 100.], vec![0.; 4]).unwrap();
    let (mut p, air, mut c) = plane();
    for _ in 0..200 {
        assert!(!p.step(0.1, air, c, &ground).unwrap().1);
    }
    assert!((p.position[0] - 900.).abs() < 1e-10);
    assert!((p.position[2] - 10.).abs() < 1e-10);
    c.bank = 0.4;
    c.lift_coefficient /= c.bank.cos();
    let a = p.acceleration(air, c).unwrap();
    assert!((a[1] + air.gravity * c.bank.tan()).abs() < 1e-12);
    assert!(a[2].abs() < 1e-12);
    let old = p.position;
    c.lift_coefficient = 2.;
    assert!(p.step(0.1, air, c, &ground).is_err());
    assert_eq!(p.position, old);
}

#[test]
fn tree_matches_static_cantilever_and_free_vibration() {
    let mut tree = Tree::new(10., 0.15, 10e9, 400., 20., 0.15, 9.81).unwrap();
    for _ in 0..3000 {
        tree.step(0.01, 10., 1.2, 0.).unwrap();
    }
    let load = 1200.;
    let exact = load * 1000. / (3. * 10e9 * std::f64::consts::FRAC_PI_4 * 0.15_f64.powi(4));
    assert!((tree.displacement() - exact).abs() < 1e-9);
    let stress = 4. * load * 10. / (std::f64::consts::PI * 0.15_f64.powi(3));
    assert!((tree.bending_stress() / stress - 1.).abs() < 1e-8);
    let mut free = Tree::new(10., 0.15, 10e9, 400., 0., 0., 9.81).unwrap();
    free.step(0.01, 0., 1.2, 2.).unwrap();
    let energy = |tree: Tree| {
        tree.velocity().powi(2)
            + (std::f64::consts::TAU * tree.frequency_hz() * tree.displacement()).powi(2)
    };
    let start = energy(free);
    for _ in 0..1000 {
        free.step(0.01, 0., 1.2, 0.).unwrap();
    }
    assert!((energy(free) / start - 1.).abs() < 1e-11);
    let old = tree.displacement();
    assert!(tree.step(f64::NAN, 0., 1., 0.).is_err());
    assert_eq!(tree.displacement(), old);
    assert!(Tree::new(10., 0.015, 10e9, 400., 20., 0.15, 9.81).is_err());
}
