use physis_equations::{DiffusionScheme, Integrator, Program, compile, coupling::Evolution, run};
use physis_syntax::parse;

fn case(dt: f64, source: &str) -> Program {
    let text = format!(
        r#"
    domain D : Volume2D<m> [box: (0..1, 0..1)]
    field u : Scalar<1> @Cell over D = 1
    field v : Scalar<1> @Cell over D = 0
    law Convert() over D {{ {source} }}
    solve Case for 1<s> {{ timestep: fixed(dt: {dt}<s>), integrator: newton }}
    "#
    );
    compile(&parse(&text).unwrap(), Some(1)).unwrap()
}

fn solve(p: &Program) -> (f64, f64) {
    let s = run(p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.integrator, Integrator::Newton);
    (s.values[0][0], s.values[1][0])
}

#[test]
fn nonlinear_conversion_matches_discrete_root_and_preserves_total() {
    let source = "d/dt(u) == -10000<1/s> * u * u
                  d/dt(v) == 10000<1/s> * u * u";
    let p = case(1., source);
    let (u, v) = solve(&p);
    let exact = 2. / (1. + 40001_f64.sqrt());
    assert!((u - exact).abs() < 1e-13);
    assert!((u + v - 1.).abs() < 1e-13);
    let reversed = source.lines().rev().collect::<Vec<_>>().join("\n");
    let (w, z) = solve(&case(1., &reversed));
    assert!((w - u).abs() < 1e-13 && (z - v).abs() < 1e-13);
    let explicit = p.with_integrator(Integrator::Explicit);
    assert!(
        run(&explicit, None, |_, _, _| unreachable!())
            .unwrap_err()
            .contains("CFL")
    );
}

#[test]
fn coupled_nonlinear_decay_converges_at_first_order() {
    // u+v=1, u'=-u(u+v)-u*v = -u(2-u), so u=2/(1+exp(2t)).
    let error = |dt| {
        let p = case(
            dt,
            "d/dt(u) == -u * (u + 2*v) / 1<s>
                         d/dt(v) == u * (u + 2*v) / 1<s>",
        );
        let (u, v) = solve(&p);
        assert!((u + v - 1.).abs() < 1e-12);
        (u - 2. / (1. + 2_f64.exp())).abs()
    };
    let ratio = error(0.01) / error(0.005);
    assert!((1.9..2.1).contains(&ratio), "{ratio}");
}

#[test]
fn pivoting_backtracking_and_new_time_forcing() {
    // I-J has a zero first pivot. u=1+u-v and v=u have u=v=1.
    let (u, v) = solve(&case(
        1.,
        "d/dt(u) == (u-v)/1<s>
                                d/dt(v) == u/1<s>",
    ));
    assert_eq!((u, v), (1., 1.));
    // An undamped trial from u=1 goes negative, outside ln's domain.
    let (u, v) = solve(&case(
        1.,
        "d/dt(u) == (-3-ln(u))/1<s>
                                d/dt(v) == t/1<s²>",
    ));
    assert!(
        (u + 2. + u.ln()).abs() < 1e-12,
        "u={u}, residual={}",
        u + 2. + u.ln()
    );
    assert_eq!(v, 1.);
}

#[test]
fn singular_newton_system_does_not_commit_or_publish_a_trial() {
    let p = case(1., "d/dt(u) == u/1<s>");
    let mut e = Evolution::new(&p).unwrap();
    let err = e.advance_to(1.).unwrap_err();
    assert!(err.contains("singular") && err.contains("cell 0"), "{err}");
    assert_eq!(e.solution().time, 0.);
    assert_eq!(e.solution().values[0][0], 1.);
    assert!(run(&p, None, |_, _, _| unreachable!()).is_err());
    e.advance_to(0.5).unwrap();
    assert!((e.solution().values[0][0] - 2.).abs() < 1e-14);
    let incompatible = p.with_diffusion_scheme(DiffusionScheme::LimitedFourthOrder);
    assert!(run(&incompatible, None, |_, _, _| unreachable!()).is_err());
}

#[test]
fn source_smaller_than_residual_tolerance_is_still_integrated() {
    let (_, v) = solve(&case(0.01, "d/dt(v) == 1e-15<1/s>"));
    assert!((v - 1e-15).abs() < 1e-28);
}
