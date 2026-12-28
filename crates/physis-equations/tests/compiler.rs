//! End-to-end numerical contracts. Construct plans solely from Physis programs.
use physis_equations::{Program, Solution, compile, run};
use physis_syntax::parse;

const MIX: &str = include_str!("../../../examples/equations/exchange_2d.phys");
const HEAT: &str = include_str!("../../../examples/equations/heat_3d.phys");
const OSCILLATOR: &str = include_str!("../../../examples/equations/oscillator.phys");

fn program(source: &str, n: usize) -> Program {
    compile(&parse(source).unwrap(), Some(n)).unwrap_or_else(|e| panic!("{e}\n{source}"))
}
fn simulate(p: &Program) -> Solution {
    run(p, None, |_, _, _| Ok(())).unwrap()
}
fn invalid(source: &str, fragment: &str) {
    let err = compile(&parse(source).unwrap(), Some(4)).unwrap_err();
    assert!(err.message.contains(fragment), "{err}");
    assert!(err.span.start < err.span.end && source.get(err.span.start..err.span.end).is_some());
}

#[test]
fn simultaneous_exchange_reproduces_the_analytic_mean_and_conserves_total() {
    let p = program(MIX, 16);
    assert_eq!(p.grid().spacing, [0.0625, 0.0625, 1.]);
    assert_eq!(
        p.operators(0).collect::<Vec<_>>(),
        ["conservative advection", "diffusion", "source"]
    );
    let solution = run(&p, None, |_, _, fields| {
        let total = fields.iter().flatten().sum::<f64>() / 256.;
        assert!((total - 1.).abs() < 1e-13);
        Ok(())
    })
    .unwrap();
    assert_eq!(solution.steps, 100);
    assert_eq!(solution.time, 0.5);
    let mean = solution.values[0].iter().sum::<f64>() / 256.;
    assert!((mean - (1. + (-1f64).exp()) * 0.5).abs() < 4e-6);
}

#[test]
fn variable_capacity_is_outside_the_divergence() {
    let p = program(HEAT, 8);
    assert_eq!(p.operators(1).collect::<Vec<_>>(), ["diffusion"]);
    assert_eq!(p.evolved().collect::<Vec<_>>(), [1]);
    let initial = run(&p, Some(0), |_, _, _| unreachable!()).unwrap();
    let solution = simulate(&p);
    assert_eq!(initial.values[0], solution.values[0]);
    let energy = |s: &Solution| {
        s.values[0]
            .iter()
            .zip(&s.values[1])
            .map(|(a, b)| a * b)
            .sum::<f64>()
    };
    assert!((energy(&solution) / energy(&initial) - 1.).abs() < 1e-13);
    assert!(solution.values[1][0] < initial.values[1][0]);
    assert!(solution.values[1][511] > initial.values[1][511]);
}

#[test]
fn fixed_step_clips_at_the_horizon_and_plans_are_reusable() {
    let p = compile(&parse(OSCILLATOR).unwrap(), None).unwrap();
    assert_eq!(p.grid().shape, [1, 1, 1]);
    let limited = run(&p, Some(2), |i, t, _| {
        assert_eq!(t, 0.001 * i as f64);
        Ok(())
    })
    .unwrap();
    assert_eq!(limited.steps, 2);
    let full = simulate(&p);
    assert_eq!(full.steps, 1571);
    assert_eq!(full.time, std::f64::consts::FRAC_PI_2);
    assert!(full.values[0][0].abs() < 3e-7);
    assert!((full.values[1][0] + 1.0).abs() < 1e-8);
}

fn model(law: &str) -> String {
    format!(
        "domain Line : Volume2D<m> [box: (0..1, 0..1)]\n\
    field u : Scalar<1> @Cell over Line = x[0] / 1<m>\n\
    law Evolution() over Line {{ {law} }}\n\
    solve Integrate for 0.01<s> {{ timestep: fixed(dt: 0.001<s>) }}"
    )
}

#[test]
fn normalized_time_derivatives_fluxes_and_sources_agree() {
    let reference = simulate(&program(
        &model("d/dt(u) == div(0.02<m²/s> * grad(u)) - u / 1<s>"),
        6,
    ));
    for law in [
        "2 * (∂u/∂t + u / 1<s>) == div(0.04<m²/s> * grad(u))",
        "div(grad(u) * 0.02<m²/s>) == d/dt(u) + u / 1<s>",
        "d/dt(2 * u) == 0.04<m²/s> * div(grad(u)) - 2 * u / 1<s>",
        "let j = -0.02<m²/s> * grad(u)\n∂u/∂t + div(j) == -u / 1<s>",
        "∂u/∂t + ∂u/∂t == 2 * (div(0.02<m²/s> * grad(u)) - u / 1<s>)",
    ] {
        let result = simulate(&program(&model(law), 6));
        assert_eq!(reference.values, result.values, "{law}");
    }
}

#[test]
fn independent_laws_are_order_invariant_and_nonlinear_sources_converge() {
    let model = |laws: &str, dt: f64| {
        format!(
            "domain P : Volume2D<m> [box: (0..1, 0..1)]\n\
    field q : Scalar<1> @Cell over P = 0.5\nfield r : Scalar<1> @Cell over P = 0\n\
    {laws}\nsolve Evolve for 1<s> {{ max_dt: {dt}<s> }}"
        )
    };
    let a = "law Growth() over P { d/dt(q) == q * (1 - q) / 1<s> }";
    let b = "law Integral() over P { d/dt(r) == q / 1<s> }";
    let solve = |a, b, dt| simulate(&program(&model(&format!("{a}\n{b}"), dt), 2));
    let coarse = solve(a, b, 0.05);
    let fine = solve(a, b, 0.025);
    assert_eq!(fine.values, solve(b, a, 0.025).values);
    let exact = 1. / (1. + (-1f64).exp());
    let error = |s: &Solution| (s.values[0][0] - exact).abs();
    assert!(error(&coarse) / error(&fine) > 3.8);
    assert!((fine.values[1][0] - ((1. + 1f64.exp()) / 2.).ln()).abs() < 1e-5);
}

#[test]
fn invalid_or_ambiguous_models_are_never_partially_solved() {
    for (law, msg) in [
        ("u == 1", "time derivative"),
        ("d/dt(u) == 1<1/s>\nd/dt(u) == 2<1/s>", "multiple evolution"),
        ("0 * d/dt(u) == u / 1<s>", "zero coefficient"),
        ("d/dt(u * u) == u / 1<s>", "inside the time derivative"),
        ("d/dt(u) == -div(0.1<m²/s> * grad(u))", "backward diffusion"),
        ("d/dt(u) == u / 0<s>", "division by zero"),
    ] {
        invalid(&model(law), msg);
    }
    invalid(
        &OSCILLATOR
            .replace(
                "∂displacement/∂t == speed",
                "∂displacement/∂t + 1<s> * ∂speed/∂t == speed",
            )
            .replace(
                "∂speed/∂t == -displacement",
                "∂displacement/∂t / 1<s> + ∂speed/∂t == -displacement",
            ),
        "coupled derivatives",
    );
    let source = model("d/dt(u) == 0<1/s>");
    invalid(
        &format!("function dot(a, b) = a * b\n{source}"),
        "shadows a built-in",
    );
    invalid(
        &source.replace("timestep:", "max_dt: 1<s>\ntimestep:"),
        "cannot be combined",
    );
    invalid(
        &source.replace("over Line {", "over Line { let u = 1\n"),
        "shadowed",
    );
    for size in [0, usize::MAX, 1_000_000] {
        assert!(compile(&parse(&source).unwrap(), Some(size)).is_err());
    }
}

#[test]
fn unstable_fixed_step_cannot_emit_a_frame() {
    let p = program(&model("d/dt(u) == div(1000<m²/s> * grad(u))"), 8);
    let error = run(&p, None, |_, _, _| panic!("accepted an unstable step")).unwrap_err();
    assert!(error.contains("fixed"), "{error}");
}

#[test]
fn diffusion_scheme_in_source_matches_the_rust_api() {
    use physis_equations::DiffusionScheme;
    let source = model("d/dt(u) == div(0.02<m²/s> * grad(u))");
    let with_scheme = |name: &str| {
        source.replace(
            "timestep:",
            &format!("diffusion_scheme: {name}\n timestep:"),
        )
    };
    let base = program(&source, 8);
    let original = simulate(&base);
    let second = simulate(&program(&with_scheme("second_order"), 8));
    assert_eq!(original.values, second.values);
    let limited = program(&with_scheme("limited_fourth_order"), 8);
    assert!(limited.to_string().contains("limited fourth order"));
    let actual = simulate(&limited);
    let expected = simulate(&base.with_diffusion_scheme(DiffusionScheme::LimitedFourthOrder));
    assert_ne!(actual.values, original.values);
    assert_eq!(actual.values, expected.values);
    invalid(&with_scheme("unlimited"), "diffusion_scheme");
}

#[test]
fn fourier_signed_flux_factors_hoist_out_of_mul_and_div() {
    let source = r#"
        domain Rod : Volume2D<m> [box: (0..1, 0..1)]
        field u : Scalar<K> @Cell over Rod = 300<K> + 10<K> * cos(x[0] / 1<m>)
        field k : Scalar<m²/s> @Cell over Rod = 0.01<m²/s>
        law HeatMul() over Rod {
            let j = -k * grad(u)
            d/dt(u) + div(2 * j) == 0<K/s>
        }
        solve Run for 0.1<s> { timestep: fixed(dt: 0.01<s>) }
    "#;
    let result_mul = simulate(&program(source, 6));
    assert!(result_mul.values[0].iter().all(|v| v.is_finite()));

    let source_div = source.replace("div(2 * j)", "div(j / 2)");
    let result_div = simulate(&program(&source_div, 6));
    assert!(result_div.values[0].iter().all(|v| v.is_finite()));
}
