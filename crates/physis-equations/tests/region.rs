use physis_equations::{
    DiffusionScheme, Integrator, Program, compile,
    coupling::{Evolution, HeatExchange},
    run,
};
use physis_syntax::parse;

const ANNULUS: &str = include_str!("../../../examples/equations/annulus.phys");

fn model(source: &str, n: usize) -> Program {
    compile(&parse(source).unwrap(), Some(n)).unwrap()
}

#[test]
fn annulus_conserves_mass_without_sources_in_the_hole() {
    let p = model(ANNULUS, 28);
    assert_eq!(p.integrator(), Integrator::Newton);
    assert!(!p.to_string().contains("optional backend"));
    assert!(
        p.clone()
            .with_integrator(Integrator::Explicit)
            .uniform_system()
            .is_err()
    );
    let expected = 0.12 * std::f64::consts::PI;
    let area = p.active_cells() as f64 / 784.;
    assert!((area - expected).abs() < 0.025);
    let mask = p.active_mask().unwrap();
    for (i, &active) in mask.iter().enumerate() {
        let d = |j: usize| ((j as f64 + 0.5) / 28. - 0.5).powi(2);
        let r2 = d(i % 28) + d(i / 28);
        assert_eq!(active, r2 > 0.04 && r2 < 0.16);
    }
    let s = run(&p, None, |_, _, v| {
        for (i, &on) in mask.iter().enumerate() {
            if !on {
                assert!(v.iter().all(|f| f[i] == 0.));
            } else {
                assert!(v[1][i] > 0. && v[2][i] > 0.);
            }
        }
        let total = v[1].iter().chain(&v[2]).sum::<f64>() / 784.;
        assert!((total - area).abs() < 1e-11, "{total} vs {area}");
        Ok(())
    })
    .unwrap();
    assert_eq!(s.steps, 100);
    assert!((s.initial_integrals[1] - area).abs() < 1e-13);
}

const SHEET: &str = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1)]
field temp : Scalar<K> @Cell over Sheet = 300<K>
law Heat() over Sheet { d/dt(temp) == 0<K/s> }
solve Test for 1<s> { max_dt: 0.1<s> }
"#;

#[test]
fn imported_masked_states_exchange_only_active_area() {
    let link = HeatExchange {
        left_capacity: 1.,
        right_capacity: 2.,
        conductance: 1.,
    };
    let a = model(SHEET, 2)
        .with_active_mask(vec![true, false, true, false])
        .unwrap();
    for n in [2, 4] {
        let full = model(SHEET, n);
        let b = full
            .clone()
            .with_active_mask((0..n * n).map(|i| i < n * n / 2).collect())
            .unwrap();
        let plan = link.overlap(&a, &b).unwrap();
        assert_eq!(plan.intersections(), n * n / 4);
        assert_eq!(plan.volume(), 0.25);
        let mut x = Evolution::from_values(&a, 0., vec![vec![400.; 4]]).unwrap();
        let mut y = Evolution::new(&b).unwrap();
        let mut other = Evolution::new(&full).unwrap();
        assert!(
            plan.advance_to(&mut x, "temp", &mut other, "temp", 1.)
                .is_err()
        );
        let q = plan.advance_to(&mut x, "temp", &mut y, "temp", 1.).unwrap();
        let expected = 0.25 * 100. * (1. - (-1.5_f64).exp()) / 1.5;
        assert!((q - expected).abs() < 1e-12, "{q} vs {expected}");
        assert_eq!(&x.solution().values[0][1..], &[0., 400., 0.]);
        assert!((x.solution().values[0][0] - 400. + 4. * q).abs() < 1e-12);
        assert!(
            (y.solution().values[0].iter().sum::<f64>() / (n * n) as f64 - 150. - q / 2.).abs()
                < 1e-12
        );
    }
    let b = model(SHEET, 2)
        .with_active_mask(vec![false, true, false, true])
        .unwrap();
    assert!(link.overlap(&a, &b).is_err());
}

#[test]
fn inactive_cells_evaluate_neither_initializers_nor_sources_or_transport_coefficients() {
    let text = r#"
domain D : Volume2D<m> [box: (0..1, 0..1), region: half]
field half : Scalar<m> @Cell over D = x[0] - 0.5<m>
field u : Scalar<1> @Cell over D = sqrt(x[0]/1<m> - 0.5)
law Heat() over D {
 d/dt(u) == div((1<m²/s> * sqrt(half/1<m>)) * grad(u)) + 1<m/s> / half
}
solve HeatCase for 0.001<s> {max_dt: 0.001<s>}
"#;
    for mode in [
        Integrator::Explicit,
        Integrator::Imex,
        Integrator::Newton,
        Integrator::GlobalNewton,
        Integrator::Auto,
    ] {
        let p = model(text, 4).with_integrator(mode);
        assert_eq!(p.active_cells(), 8);
        let s = run(&p, None, |_, _, _| Ok(())).unwrap();
        for row in s.values[1].chunks_exact(4) {
            assert_eq!(row[0..2], [0., 0.]);
            assert!(row[2] > 0. && row[3] > 0.);
        }
    }
}

#[test]
fn masked_slabs_block_every_axis_including_fourth_order_and_periodic_seams() {
    for axis in 0..3 {
        let text = format!(
            r#"
domain D : Volume3D<m> [box: (0..1, 0..1, 0..1), boundary: periodic]
field u : Scalar<1> @Cell over D = x[{axis}] / 1<m>
law Diffuse() over D {{ d/dt(u) == div(0.12<m²/s> * grad(u)) }}
solve Example for 0.1<s> {{max_dt: 0.005<s>}}
"#
        );
        let col = |i: usize| (i / 6_usize.pow(axis)) % 6;
        let mask = (0..216).map(|i| !matches!(col(i), 2 | 5)).collect();
        let p = model(&text, 6).with_active_mask(mask).unwrap();
        for (integrator, scheme) in [
            (Integrator::Explicit, DiffusionScheme::SecondOrder),
            (Integrator::Explicit, DiffusionScheme::LimitedFourthOrder),
            (Integrator::Imex, DiffusionScheme::SecondOrder),
            (Integrator::GlobalNewton, DiffusionScheme::SecondOrder),
        ] {
            let s = run(
                &p.clone()
                    .with_integrator(integrator)
                    .with_diffusion_scheme(scheme),
                None,
                |_, _, _| Ok(()),
            )
            .unwrap();
            for (i, &v) in s.values[0].iter().enumerate() {
                match col(i) {
                    2 | 5 => assert_eq!(v, 0.),
                    0 | 1 => assert!((1. / 12.0..3. / 12.0).contains(&v)),
                    _ => assert!((7. / 12.0..9. / 12.0).contains(&v)),
                }
            }
            for first in [0, 3] {
                let sum = s.values[0]
                    .iter()
                    .enumerate()
                    .filter_map(|(i, v)| (col(i) / 3 == first / 3).then_some(v))
                    .sum::<f64>();
                let expected = (first as f64 + 1.) * 12.;
                assert!((sum - expected).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn conservative_advection_and_constant_sources_respect_mask() {
    let text = r#"
domain D : Volume2D<m> [box: (0..1, 0..1)]
field v : Vector<m/s> @Edge over D = (1,0)<m/s>
field u : Scalar<1> @Cell over D = 1
law Move() over D { d/dt(u) + div(v*u) == 2<1/s> }
solve Example for 0.3<s> {max_dt: 0.005<s>}
"#;
    let p = model(text, 4)
        .with_active_mask([true, true, false, true].repeat(4))
        .unwrap();
    for mode in [
        Integrator::Explicit,
        Integrator::Newton,
        Integrator::GlobalNewton,
    ] {
        let s = run(&p.clone().with_integrator(mode), None, |_, _, _| Ok(())).unwrap();
        for row in s.values[0].chunks_exact(4) {
            assert!(row[0] < row[1]);
            assert!((row[0] + row[1] - 3.2).abs() < 1e-12);
            assert_eq!(row[2], 0.);
            assert!((row[3] - 1.6).abs() < 1e-12);
        }
    }
}

#[test]
fn empty_mismatched_and_evolving_masks_are_rejected() {
    let p = model(SHEET, 2);
    assert!(p.clone().with_active_mask(vec![false; 4]).is_err());
    assert!(p.with_active_mask(vec![true; 3]).is_err());
    for src in [
        ANNULUS.replace("region: ring", "region: a"),
        ANNULUS.replace("region: ring", "region: 1"),
        ANNULUS.replace("region: ring", "region: bogus"),
        ANNULUS.replace("region: ring", "region: b"),
        ANNULUS.replace("0.16<m²>", "0<m²>"),
        ANNULUS.replace("0.16<m²>", "t * 1<m²/s>"),
    ] {
        assert!(compile(&parse(&src).unwrap(), Some(16)).is_err(), "{src}");
    }
}
