use physis_equations::{Program, compile, run_tetrahedral};
use physis_syntax::parse;
const MODULE: &str = include_str!("../../../examples/equations/mesh_heat.phys");
const P: [[f64; 3]; 4] = [[0.; 3], [0.5, 0., 0.], [0., 0.5, 0.], [0., 0., 0.5]];

fn program(text: &str) -> Program {
    compile(&parse(text).unwrap(), Some(2)).unwrap()
}

#[test]
fn skew_shape_integrates_affine_heat_and_constant_forcing() {
    let p = program(MODULE);
    for ids in [[0, 1, 2, 3], [2, 1, 0, 3]] {
        let s = run_tetrahedral(&p, &P, &[ids]).unwrap();
        assert!((s.volume - 1. / 48.).abs() < 1e-15);
        assert!((s.initial_integral / s.volume - 302.5).abs() < 1e-12);
        assert!((s.integral / s.volume - 302.7).abs() < 1e-12);
        assert!(s.values[1] < 310.2 && s.values[0] > 300.2);
        // Difference between two equal-mass outer nodes is an eigenmode.
        let decay = (-4. * 0.02_f64 * 0.1 / 0.25).exp();
        assert!((s.values[1] - s.values[2] - 10. * decay).abs() < 1e-6);
    }
}

#[test]
fn degenerate_invalid_overlapping_and_unstable_inputs_fail() {
    let p = program(MODULE);
    for cells in [
        &[][..],
        &[[0, 1, 2, 4]],
        &[[0, 1, 2, 2]],
        &[[0, 1, 2, 3], [2, 1, 0, 3]],
    ] {
        assert!(run_tetrahedral(&p, &P, cells).is_err());
    }
    for x in [1., f64::NAN, 0.] {
        let mut points = P;
        points[1][0] = x;
        assert!(run_tetrahedral(&p, &points, &[[0, 1, 2, 3]]).is_err());
    }
    let p = program(
        &MODULE
            .replace("max_dt : 10<ms>", "timestep: fixed(dt: 0.1<s>)")
            .replace("0.02<", "20<"),
    );
    assert!(
        run_tetrahedral(&p, &P, &[[0, 1, 2, 3]])
            .unwrap_err()
            .contains("CFL")
    );
}

#[test]
fn insulated_cube_converges_to_cosine_solution() {
    let p = program(
        &MODULE
            .replace("-0.8..0.8", "0..1")
            .replace(
                "20<K/m> * x[0]",
                "20<K> * cos(3.141592653589793<1/m> * x[0])",
            )
            .replace("0.1<s>", "0.5<s>"),
    );
    let mut errors = vec![];
    for n in [4usize, 8, 16] {
        let mut nodes = vec![];
        let mut cells = vec![];
        let s = n + 1;
        for k in 0..=n {
            for j in 0..=n {
                for i in 0..=n {
                    let a = nodes.len();
                    nodes.push([i, j, k].map(|q| q as f64 / n as f64));
                    if i < n && j < n && k < n {
                        let d = a + 1 + s + s * s;
                        for (u, v) in [
                            (1, s),
                            (s, 1),
                            (s, s * s),
                            (s * s, s),
                            (1, s * s),
                            (s * s, 1),
                        ] {
                            cells.push([a, a + u, a + u + v, d]);
                        }
                    }
                }
            }
        }
        let sol = run_tetrahedral(&p, &nodes, &cells).unwrap();
        assert!((sol.volume - 1.).abs() < 1e-13);
        assert!((sol.integral - 301.).abs() < 1e-10);
        let pi = std::f64::consts::PI;
        let rms = nodes
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let exact = 301. + 20. * (-pi * pi * 0.02 * 0.5).exp() * (pi * p[0]).cos();
                (sol.values[i] - exact).powi(2) * sol.volumes[i]
            })
            .sum::<f64>()
            .sqrt();
        errors.push(rms);
    }
    println!("weighted RMS errors in K: {errors:?}");
    assert!(errors[2] < 0.03 && errors.windows(2).all(|e| e[0] > 2. * e[1]));
}

#[test]
fn integral_step_count_survives_roundoff() {
    let p = program(&MODULE.replace("0.1<s>", "0.07<s>"));
    let s = run_tetrahedral(&p, &P, &[[0, 1, 2, 3]]).unwrap();
    assert_eq!(s.steps, 7);
    assert!((s.integral / s.volume - 302.64).abs() < 1e-11);
}
