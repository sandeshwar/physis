use physis_equations::{DiffusionScheme, Integrator, Program, compile, coupling::Evolution, run};
use physis_syntax::parse;

const SHEET: &str = include_str!("../../../examples/equations/global_newton.phys");

fn model(text: &str, resolution: usize) -> Program {
    compile(&parse(text).unwrap(), Some(resolution)).unwrap()
}

fn simple(source: &str, n: usize) -> Program {
    model(
        &format!(
            r#"
domain D : Volume2D<m> [box: (0..1, 0..1)]
field u : Scalar<1> @Cell over D = 1
field v : Scalar<1> @Cell over D = 0
law Convert() over D {{ {source} }}
solve Run for 1<s> {{ timestep: fixed(dt: 1<s>), integrator: global_newton }}
"#
        ),
        n,
    )
}

#[test]
fn unsplit_nonlinear_reaction_includes_new_conductivity_and_conserves_total() {
    let p = model(SHEET, 20);
    assert_eq!(p.integrator(), Integrator::GlobalNewton);
    assert!(p.to_string().contains("Global Newton"));
    assert!(p.uniform_system().is_err());
    let n = p.grid().shape[0];
    let dt = 0.005;
    let mut old = run(&p, Some(0), |_, _, _| unreachable!()).unwrap().values;
    let s = run(&p, None, |_, _, fields| {
        let (a, b) = (&fields[0], &fields[1]);
        assert!((a.iter().chain(b).sum::<f64>() / (n * n) as f64 - 1.).abs() < 1e-12);
        for i in 0..n * n {
            let mut da = -(a[i] * a[i] - b[i]) / dt;
            let mut db = -da;
            for j in [
                (i % n > 0).then(|| i - 1),
                (i % n + 1 < n).then_some(i + 1),
                (i >= n).then(|| i - n),
                (i + n < n * n).then_some(i + n),
            ]
            .into_iter()
            .flatten()
            {
                let k = 0.2 / ((1. + b[i]).recip() + (1. + b[j]).recip());
                da += k * (a[j] - a[i]) * (n * n) as f64;
                db += 0.02 * (b[j] - b[i]) * (n * n) as f64;
            }
            assert!((a[i] - old[0][i] - dt * da).abs() < 2e-12);
            assert!((b[i] - old[1][i] - dt * db).abs() < 1e-12);
        }
        old.clone_from_slice(fields);
        Ok(())
    })
    .unwrap();
    assert_eq!((s.steps, s.max_courant), (20, 0.));
}

#[test]
fn cross_diffusion_and_two_periodic_faces_match_discrete_solution() {
    // The alternating x mode [1,-1] has a discrete Laplacian of -16.
    // A 2x2 system on its amplitudes gives [17,8; 4,17] [u;v] = [1;0].
    let src = r#"
domain D : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
field u : Scalar<1> @Cell over D = 2 - 4 * x[0] / 1<m>
field v : Scalar<1> @Cell over D = 0
law Mix() over D {
    d/dt(v) == div(1<m²/s> * grad(v)) + div(0.25<m²/s> * grad(u))
    d/dt(u) == div(1<m²/s> * grad(u)) + div(0.5<m²/s> * grad(v))
}
solve Run for 1<s> { timestep: fixed(dt: 1<s>), integrator: global_newton }
"#;
    let p = model(src, 2);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 1);
    for (i, sgn) in [1., -1., 1., -1.].into_iter().enumerate() {
        assert!((s.values[0][i] - sgn * 17. / 257.).abs() < 1e-13);
        assert!((s.values[1][i] + sgn * 4. / 257.).abs() < 1e-13);
    }
    let split = p.with_integrator(Integrator::Newton);
    assert!(
        run(&split, None, |_, _, _| unreachable!())
            .unwrap_err()
            .contains("CFL")
    );
}

#[test]
fn damped_log_source_and_end_time_forcing() {
    let p = simple("d/dt(u) == (-3-ln(u))/1<s>\nd/dt(v) == t/1<s²>", 2);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    let u = s.values[0][0];
    assert!((u + 2. + u.ln()).abs() < 1e-12);
    assert!((s.values[1][0] - 1.).abs() < 1e-12);
}

#[test]
fn rollback_after_a_failed_trial_preserves_reusable_state() {
    let p = simple("d/dt(u) == u/1<s>", 4);
    let mut e = Evolution::new(&p).unwrap();
    let err = e.advance_to(1.).unwrap_err();
    assert!(err.contains("singular") && err.contains("cell 0"), "{err}");
    assert_eq!(e.solution().time, 0.);
    assert_eq!(e.solution().values[0][0], 1.);
    assert!(run(&p, None, |_, _, _| unreachable!()).is_err());
    e.advance_to(0.5).unwrap();
    assert!((e.solution().values[0][0] - 2.).abs() < 1e-13);
}

#[test]
fn invalid_diffusion_and_incompatible_scheme_rejected() {
    let p = simple("d/dt(u) == div((1 - 2 * u) * 1<m²/s> * grad(u))", 3);
    let error = run(&p, None, |_, _, _| unreachable!()).unwrap_err();
    assert!(error.contains("negative diffusion"), "{error}");
    let p = p.with_diffusion_scheme(DiffusionScheme::LimitedFourthOrder);
    assert!(
        run(&p, None, |_, _, _| unreachable!())
            .unwrap_err()
            .contains("second_order")
    );
    let text = SHEET.replace(
        "integrator:",
        "diffusion_scheme: limited_fourth_order, integrator:",
    );
    assert!(compile(&parse(&text).unwrap(), Some(4)).is_err());
}

#[test]
fn temporal_refinement_converges_to_neumann_mode() {
    let error = |steps: usize| {
        let n = 10;
        let p = model(
            &format!(
                r#"
domain D : Volume2D<m> [box: (0..1, 0..1)]
field u : Scalar<1> @Cell over D = cos(3.141592653589793 * x[0] / 1<m>)
law Decay() over D {{
    d/dt(u) == div(0.1<m²/s> * grad(u)) - u / 2<s>
}}
solve Run for 1<s> {{timestep: fixed(dt: {}<s>), integrator: global_newton}}
"#,
                1. / steps as f64
            ),
            n,
        );
        let s = run(&p, None, |_, _, _| Ok(())).unwrap();
        assert_eq!(s.steps, steps);
        let theta = std::f64::consts::PI / (2 * n) as f64;
        let rate = 0.5 + 0.4 * (n as f64 * theta.sin()).powi(2);
        let expected = theta.cos() * (-rate).exp();
        (s.values[0][0] - expected).abs()
    };
    let ratio = error(20) / error(40);
    assert!((1.94..2.05).contains(&ratio), "{ratio}");
}

#[test]
fn prescribed_gradient_and_evolving_scale_use_the_same_end_state() {
    // With h=1/2 the two columns have Laplacians +1/4 and -1/4.
    let p = model(
        r#"
domain D : Volume2D<m> [box: (0..1, 0..1)]
field v : Scalar<1> @Cell over D = x[0] / 8<m>
field u : Scalar<1> @Cell over D = 1
law Forced() over D { d/dt(u) == u * div(1<m²/s> * grad(v)) }
solve Run for 1<s> { timestep: fixed(dt: 1<s>), integrator: global_newton }
"#,
        2,
    );
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.values[0], [0.03125, 0.09375].repeat(2));
    for row in s.values[1].chunks_exact(2) {
        assert!((row[0] - 4. / 3.).abs() < 1e-13);
        assert!((row[1] - 0.8).abs() < 1e-13);
    }
}

#[test]
fn advection_still_obeys_the_cfl_limit() {
    let p = model(
        r#"
domain D : Volume2D<m> [box: (0..1, 0..1)]
field v : Vector<m/s> @Edge over D = (1,0)<m/s>
field u : Scalar<1> @Cell over D = 1
law Move() over D {
    d/dt(u) + div(v*u) == div(5<m²/s> * grad(u)) - u / 0.01<s>
}
solve Run for 1<s> { timestep: fixed(dt: 1<s>), integrator: global_newton }
"#,
        8,
    );
    let err = run(&p, None, |_, _, _| unreachable!()).unwrap_err();
    assert!(err.contains("CFL"), "{err}");
}

#[test]
fn failed_line_search_leaves_no_trial_in_the_next_call() {
    // At dt=1 no real root exists for u = 1 + u^2.
    let p = simple("d/dt(u) == u*u/1<s>", 3);
    let mut e = Evolution::new(&p).unwrap();
    let err = e.advance_to(1.).unwrap_err();
    assert!(err.contains("global Newton"), "{err}");
    assert_eq!(e.solution().values[0], vec![1.; 9]);
    e.advance_to(0.1).unwrap();
    for &x in &e.solution().values[0] {
        assert!((x - 1. - 0.1 * x * x).abs() < 1e-12);
    }
}
