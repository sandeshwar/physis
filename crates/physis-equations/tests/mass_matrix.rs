use physis_equations::{compile, run};
use physis_syntax::parse;
const RATES: &str = include_str!("../../../examples/equations/coupled_rates.phys");
fn solve(src: &str) -> Vec<Vec<f64>> {
    let items = parse(src).unwrap();
    let plan = compile(&items, Some(4)).unwrap();
    run(&plan, None, |_, _, _| Ok(())).unwrap().values
}

#[test]
fn mixed_derivatives_are_eliminated_once_in_si_units() {
    let values = solve(RATES);
    for (v, t) in values.iter().zip([302., 301.]) {
        assert!(v.iter().all(|x| (x - t).abs() < 1e-10));
    }
    let oscillator = include_str!("../../../examples/equations/oscillator.phys");
    let mixed = oscillator.replace(
        "∂displacement/∂t == speed",
        "∂displacement/∂t + 1<s> * ∂speed/∂t == speed - displacement / 1<s>",
    );
    for (v, w) in solve(&mixed)
        .iter()
        .flatten()
        .zip(solve(oscillator).iter().flatten())
    {
        assert!((v - w).abs() < 1e-10);
    }
}

#[test]
fn spatial_rhs_and_pivoting_preserve_the_solution() {
    let diffusion = "∇ · (0.01<m²/s> * ∇a)";
    let src = RATES
        .replace("= 300<K>", "= 300<K> + 2<K> * cos(x[0] / 1<m>)")
        .replace("2 * ∂a/∂t + ∂b/∂t == 5<K/s>", "∂b/∂t == 1<K/s>")
        .replace(
            "∂a/∂t + 3 * ∂b/∂t == 5<K/s>",
            &format!("∂a/∂t + ∂b/∂t == {diffusion} + 1<K/s>"),
        );
    let isolated = src.replace(
        &format!("∂a/∂t + ∂b/∂t == {diffusion} + 1<K/s>"),
        &format!("∂a/∂t == {diffusion}"),
    );
    assert_eq!(solve(&src), solve(&isolated));
}

#[test]
fn reject_incomplete_variable_and_nearly_singular_systems() {
    let row = "∂a/∂t + 3 * ∂b/∂t == 5<K/s>";
    for (src, why) in [
        (RATES.replace(row, ""), "square"),
        (RATES.replace("3 * ∂b", "(b / 1<K>) * ∂b"), "constant"),
        (
            RATES.replace("3 * ∂b", "0.5000000000000001 * ∂b"),
            "singular",
        ),
    ] {
        let err = compile(&parse(&src).unwrap(), Some(2)).unwrap_err();
        assert!(err.message.contains(why), "{err}");
    }
}
