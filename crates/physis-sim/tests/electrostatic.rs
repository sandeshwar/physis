use physis_sim::electrostatic::{EPSILON_0, Node::*, solve};

#[test]
fn plates_produce_the_expected_constant_field_on_every_axis() {
    for a in 0..3 {
        let s = solve(
            [7; 3],
            0.01,
            1.,
            |i| match i[a] {
                0 => Electrode(6.),
                6 => Electrode(0.),
                _ => Charge(0.),
            },
            1e-12,
            100,
        )
        .unwrap();
        assert!(s.relative_residual < 1e-12);
        for e in s.electric {
            for (k, v) in e.into_iter().enumerate() {
                assert!((v - if k == a { 100. } else { 0. }).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn charged_slab_has_parabolic_potential_and_linear_field() {
    // rho / epsilon = 2 V/m², grounded ends a metre apart.
    let s = solve(
        [51, 1, 1],
        0.02,
        3.,
        |[i, _, _]| {
            if i == 0 || i == 50 {
                Electrode(0.)
            } else {
                Charge(6. * EPSILON_0)
            }
        },
        1e-11,
        100,
    )
    .unwrap();
    for (i, e) in s.electric.iter().enumerate() {
        let x = 0.02 * i as f64;
        assert!((s.voltage[i] - x * (1. - x)).abs() < 1e-10);
        assert!((e[0] - (2. * x - 1.)).abs() < 1e-9);
    }
}

/// Combine the OBJ importer with the field solver. A conducting prism at
/// 5 V is enclosed in a grounded box. Reflection in x and z leaves the
/// geometry unchanged, so a sensor above the tip should see only Ey.
#[test]
fn prism_in_a_grounded_box() {
    use physis_discir::Grid3D;
    use physis_sim::geometry::Mesh;

    let prism = Mesh::from_obj(include_str!("../../../examples/simulation/prism.obj")).unwrap();
    // Pad by half a cell so that the grid centres run from -2 to 2 m.
    let grid = Grid3D::new(-2.125, -2.125, -2.125, 2.125, 2.125, 2.125, 17, 17, 17).unwrap();
    let solid = prism.rasterize(&grid).unwrap();
    let result = solve(
        [17; 3],
        grid.dx(),
        1.,
        |[i, j, k]| {
            if [i, j, k].iter().any(|&n| n == 0 || n == 16) {
                Electrode(0.)
            } else if solid.contains(i, j, k) {
                Electrode(5.)
            } else {
                Charge(0.)
            }
        },
        1e-12,
        300,
    )
    .unwrap();
    assert!(result.voltage.iter().all(|v| (0.0..=5.0).contains(v)));
    let center = grid.flat_index(8, 8, 8);
    assert_eq!(result.voltage[center], 5.0);
    assert_eq!(result.electric[center], [0.; 3]);
    let probe = grid.flat_index(8, 13, 8);
    let [ex, ey, ez] = result.electric[probe];
    println!(
        "0.5 m above the tip: {:.6} V, Ey = {ey:.6} V/m",
        result.voltage[probe]
    );
    assert!(result.voltage[probe] > 0. && result.voltage[probe] < 5.);
    assert!(ey > 0. && ex.abs() < 1e-10 && ez.abs() < 1e-10);
}

#[test]
fn detects_singular_nonfinite_and_unconverged_problems() {
    for node in [Charge(0.), Electrode(f64::NAN)] {
        assert!(solve([4; 3], 1., 1., |_| node, 1e-8, 50).is_err());
    }
    assert!(
        solve(
            [4; 3],
            1.,
            1.,
            |i| if i[0] == 0 { Electrode(1.) } else { Charge(0.) },
            1e-8,
            1
        )
        .is_err()
    );
}
