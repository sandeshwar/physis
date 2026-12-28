//! Public contracts for directional implicit diffusion and automatic selection.
use physis_equations::{DiffusionScheme, Integrator, Program, compile, run};
use physis_syntax::parse;
use std::f64::consts::{PI, TAU};

const EXCHANGE: &str = include_str!("../../../examples/equations/stiff_exchange.phys");
const BLOCK: &str = include_str!("../../../examples/equations/heat_3d.phys");

fn model(source: &str, n: usize) -> Program {
    compile(&parse(source).unwrap(), Some(n)).unwrap()
}

fn cosine(n: usize, dt: f64, boundary: &str) -> Program {
    let frequency = if boundary == "periodic" { TAU } else { PI };
    model(
        &format!(
            r#"
domain Cube : Volume3D<m> [box: (0..1, 0..1, 0..1), boundary: {boundary}]
field u : Scalar<1> @Cell over Cube = cos({frequency} * x[0] / 1<m>) * cos({frequency} * x[2] / 1<m>)
law Spread() over Cube {{ d/dt(u) == div(0.2<m²/s> * grad(u)) }}
solve Relax for 0.1<s> {{
    timestep: fixed(dt: {dt}<s>)
    integrator: imex
}}
"#
        ),
        n,
    )
}

#[test]
fn line_solves_match_discrete_modes_on_all_axes_and_small_extents() {
    for boundary in ["periodic", "no_flux"] {
        for n in [2, 3, 5, 8, 16] {
            let p = cosine(n, 0.1, boundary);
            let old = run(&p, Some(0), |_, _, _| unreachable!()).unwrap();
            let s = run(&p, None, |_, _, _| Ok(())).unwrap();
            assert_eq!(s.steps, 1);
            assert_eq!(s.max_courant, 0.);
            let angle = if boundary == "periodic" { TAU } else { PI } / (2. * n as f64);
            let decay = (1. + 4. * 0.1 * 0.2 * (n as f64 * angle.sin()).powi(2)).powi(-2);
            for (&u, &v) in old.values[0].iter().zip(&s.values[0]) {
                assert!((u * decay - v).abs() < 1e-13, "{boundary} n={n} {u} {v}");
            }
        }
    }
}

#[test]
fn implicit_diffusion_converges_at_first_order_in_time() {
    let error = |dt| {
        let n = 8;
        let p = cosine(n, dt, "periodic");
        let s = run(&p, None, |_, _, _| Ok(())).unwrap();
        let amplitude = (-8. * 0.1 * 0.2 * (n as f64 * (PI / n as f64).sin()).powi(2)).exp();
        let expected = amplitude * (PI / n as f64).cos().powi(2);
        (s.values[0][0] - expected).abs()
    };
    let ratio = error(0.01) / error(0.005);
    assert!((1.9..2.1).contains(&ratio), "{ratio}");
}

#[test]
fn automatic_selection_and_coupled_conservation() {
    let p = model(EXCHANGE, 24);
    assert_eq!(p.integrator(), Integrator::Auto);
    let s = run(&p, None, |_, _, values| {
        let average = values.iter().flatten().sum::<f64>() / (2. * 24. * 24.);
        assert!((average - 300.).abs() < 1e-9);
        Ok(())
    })
    .unwrap();
    assert_eq!(s.integrator, Integrator::Imex);
    assert_eq!(s.steps, 100);
    assert!(
        (s.values[0].iter().sum::<f64>() / 576. - (300. + 10. * (-0.5_f64).exp())).abs() < 2e-5
    );
    let small = model(EXCHANGE, 4);
    assert_eq!(
        run(&small, None, |_, _, _| Ok(())).unwrap().integrator,
        Integrator::Explicit
    );
    let explicit = p.with_integrator(Integrator::Explicit);
    assert!(run(&explicit, None, |_, _, _| Ok(())).unwrap().steps > 1000);
}

#[test]
fn variable_conductivity_and_capacity_preserve_weighted_energy_and_bounds() {
    for periodic in [true, false] {
        let source = BLOCK
            .replace("2.0<W/(m*K)>", "300<W/(m*K)>")
            .replace("m.conductivity *", "(1 + x[2] / 1<m>) * m.conductivity *")
            .replace("no_flux", if periodic { "periodic" } else { "no_flux" });
        let p = model(&source, 12).with_integrator(Integrator::Imex);
        let old = run(&p, Some(0), |_, _, _| unreachable!()).unwrap();
        let heat = |a: &[Vec<f64>]| a[0].iter().zip(&a[1]).map(|(&c, &t)| c * t).sum::<f64>();
        let initial = heat(&old.values);
        let s = run(&p, None, |_, _, values| {
            assert!((heat(values) / initial - 1.).abs() < 1e-12);
            assert!(values[1].iter().all(|v| (290.0..310.0).contains(v)));
            Ok(())
        })
        .unwrap();
        assert_eq!(s.steps, 100);
        assert!((s.values[1][0] - old.values[1][0]).abs() > 1.);
    }
}

#[test]
fn stiff_periodic_pair_includes_two_faces_and_preserves_mass() {
    let source = r#"
domain Strip : Volume2D<m> [box: (0..2, 0..1), adaptive: 1<m>..1<m>, boundary: periodic]
field u : Scalar<1> @Cell over Strip = x[0] / 1<m>
law Heat() over Strip { d/dt(u) == div(1e14<m²/s> * grad(u)) }
solve Relax for 1<s> { integrator: imex, timestep: fixed(dt: 1<s>) }
"#;
    let p = compile(&parse(source).unwrap(), None).unwrap();
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    let u = &s.values[0];
    assert_eq!(u.len(), 2);
    let exact = 1. / (1. + 4e14);
    assert!((u[1] - u[0] - exact).abs() < 5e-16);
    assert!((u[0] + u[1] - 2.).abs() < 5e-16);
}

#[test]
fn explicit_coupling_still_checks_cfl_and_invalid_declarations_fail() {
    let bad = EXCHANGE
        .replace("max_dt : 2.5<ms>", "timestep: fixed(dt: 0.25<s>)")
        .replace("/ 1<s>", "/ 0.001<s>");
    let err = run(&model(&bad, 16), None, |_, _, _| unreachable!()).unwrap_err();
    assert!(err.contains("CFL"), "{err}");
    let scheme = DiffusionScheme::LimitedFourthOrder;
    let p = model(EXCHANGE, 8)
        .with_integrator(Integrator::Imex)
        .with_diffusion_scheme(scheme);
    assert!(run(&p, None, |_, _, _| unreachable!()).is_err());
    let auto = p.with_integrator(Integrator::Auto);
    assert_eq!(
        run(&auto, Some(1), |_, _, _| Ok(())).unwrap().integrator,
        Integrator::Explicit
    );
    for mode in [
        "unknown",
        "imex\n    diffusion_scheme: limited_fourth_order",
    ] {
        assert!(compile(&parse(&EXCHANGE.replace("auto", mode)).unwrap(), Some(8)).is_err());
    }
}
