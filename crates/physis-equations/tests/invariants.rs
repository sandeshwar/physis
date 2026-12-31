//! Invariant: every term written in a law either changes the result or is
//! rejected. A term the compiler accepts and then ignores is a silently wrong
//! answer.
//!
//! Each case is a program with a `{k}` in one term. It is compiled and run with
//! two different values of `k`: either the compiler refuses the program, or
//! the two runs differ.
use physis_equations::{compile, run};
use physis_syntax::parse;

/// Splitmix64, so that the sweep is varied and repeatable.
struct Random(u64);

impl Random {
    fn between(&mut self, low: f64, high: f64) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        low + (high - low) * (z >> 11) as f64 / (1_u64 << 53) as f64
    }
}

/// Every field's final values by name, derived ones included, or the compiler's or runtime's refusal.
fn outcome(source: &str, cells: usize) -> Result<Vec<(String, Vec<f64>)>, String> {
    let items = parse(source).unwrap_or_else(|e| panic!("{e:?}\n{source}"));
    let program = compile(&items, Some(cells)).map_err(|e| e.to_string())?;
    let solution = run(&program, None, |_, _, _| Ok(())).map_err(|e| e.to_string())?;
    let derived = (0..program.derived().len())
        .map(|i| {
            let values = program.derived_values(i, &solution.values, solution.time)?;
            Ok((program.derived()[i].name.clone(), values))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok(program
        .field_names()
        .map(str::to_owned)
        .zip(solution.values)
        .chain(derived)
        .collect())
}

/// Equal to within solver tolerance.
fn same(first: &[(String, Vec<f64>)], second: &[(String, Vec<f64>)]) -> bool {
    first.iter().zip(second).all(|((_, a), (_, b))| {
        a.iter()
            .zip(b)
            .all(|(a, b)| (a - b).abs() <= 1e-7 * a.abs().max(b.abs()))
    })
}

/// `None` when the term is honoured or refused, else what went wrong.
fn ignored(template: &str, k: [f64; 2], cells: usize) -> Option<String> {
    let [first, second] = k.map(|k| outcome(&template.replace("{k}", &format!("{k}")), cells));
    match (first, second) {
        (Ok(first), Ok(second)) if same(&first, &second) => Some(format!(
            "k = {} and k = {} give the same results",
            k[0], k[1]
        )),
        _ => None,
    }
}

fn check(cases: &[(&str, String)], cells: usize, draws: usize, seed: u64) {
    let mut random = Random(seed);
    let mut failures = Vec::new();
    for (name, template) in cases {
        for _ in 0..draws {
            let k = [random.between(3.0, 4.0), random.between(5.0, 7.0)];
            if let Some(problem) = ignored(template, k, cells) {
                failures.push(format!("{name}: {problem}"));
                break;
            }
        }
    }
    assert!(
        failures.is_empty(),
        "terms ignored:\n{}",
        failures.join("\n")
    );
}

/// `laws` over a small periodic grid. `u` and `y` evolve; `z` and `w` have no
/// equation of their own unless a case gives one; `q` and `r` are inputs.
fn scalar_program(laws: &str) -> String {
    format!(
        r#"
domain D : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
field u : Scalar<1> @Cell over D = 0.25
field y : Scalar<1> @Cell over D = 1.5 + sin(6.283185307179586 * x[0] / 1<m>)
field z : Scalar<1> @Cell over D = 0.5
field w : Scalar<1> @Cell over D = 0.75
field q : Scalar<1> @Cell over D = 2 + sin(6.283185307179586 * x[1] / 1<m>)
field r : Scalar<1> @Cell over D = 0.125
{laws}
solve S for 1<s> {{ max_dt: 100<ms> }}
"#
    )
}

/// Algebraic laws beside `u' = z`, in every arrangement of their terms.
#[test]
fn every_algebraic_term_changes_the_result_or_is_rejected() {
    let algebraic = [
        "z == q + {k} * r",
        "q + {k} * r == z",
        "0 == z - q - {k} * r",
        "z - q - {k} * r == 0",
        "0 == z - (q + {k} * r)",
        "0 == z + q + {k} * r",
        "0 == q + {k} * r - z",
        "z - {k} * q == r",
        "0 == z - {k}",
        "0 == z * {k} - q",
        "0 == {k} * z - q",
        "0 == r - {k} * z",
        "0 == r - q - {k} * z",
        "0 == z * z + z - {k} * q",
        "z * z + q == {k}",
        "z == {k} * z + q",
        "z == {k} * u + q",
        "z == {k} * t / 1<s>",
        "0 == z - {k} * x[0] / 1<m>",
        "z == q + {k} * div(grad(z)) * 1<m^2>",
    ];
    let mut cases: Vec<(&str, String)> = algebraic
        .iter()
        .map(|law| {
            let laws =
                format!("law A() over D {{ {law} }}\nlaw B() over D {{ d/dt(u) == z / 1<s> }}");
            (*law, scalar_program(&laws))
        })
        .collect();
    // Constraints on fields that already evolve or already have a law, and
    // second laws for the same unknown.
    for law in [
        "u == {k}",
        "0 == u - {k}",
        "{k} == u + y",
        "0 == t / 1<s> - {k}",
        "1 == {k}",
        "z == {k}",
        "0 == z - {k} * q - 1",
    ] {
        let laws = format!(
            "law A() over D {{ z == q }}\nlaw B() over D {{ d/dt(u) == z / 1<s> }}\n\
             law C() over D {{ d/dt(y) == 1 / 1<s> }}\nlaw E() over D {{ {law} }}"
        );
        cases.push((law, scalar_program(&laws)));
    }
    check(&cases, 4, 5, 1);
}

/// A definition of a field that nothing reads: the field is an output.
#[test]
fn a_definition_nothing_reads_changes_the_result_or_is_rejected() {
    let laws = "law A() over D { r == {k} * z }\nlaw B() over D { d/dt(u) == z / 1<s> }";
    check(&[("r == {k} * z", scalar_program(laws))], 4, 5, 4);
}

/// Source terms, factors and duplicate laws of the finite-volume equations.
#[test]
fn every_evolution_term_changes_the_result_or_is_rejected() {
    let single = [
        "d/dt(u) == {k} * q / 1<s>",
        "d/dt(u) == q / 1<s> + {k} * r / 1<s>",
        "d/dt(u) + {k} * u / 1<s> == q / 1<s>",
        "{k} * d/dt(u) == q / 1<s>",
        "d/dt(u) * {k} == q / 1<s>",
        "d/dt(u) == q / 1<s> - {k} * u / 1<s>",
        "d/dt(u) == {k}<m^2/s> * div(grad(y))  + q / 1<s>",
    ];
    let mut cases: Vec<(&str, String)> = single
        .iter()
        .map(|law| (*law, scalar_program(&format!("law A() over D {{ {law} }}"))))
        .collect();
    for (name, laws) in [
        (
            "two laws for u, first",
            "law A() over D { d/dt(u) == {k} / 1<s> }\nlaw B() over D { d/dt(u) == q / 1<s> }",
        ),
        (
            "two laws for u, second",
            "law A() over D { d/dt(u) == q / 1<s> }\nlaw B() over D { d/dt(u) == {k} / 1<s> }",
        ),
        (
            "two statements in one law",
            "law A() over D {\n d/dt(u) == {k} / 1<s>\n d/dt(u) == q / 1<s>\n }",
        ),
    ] {
        cases.push((name, scalar_program(laws)));
    }
    check(&cases, 4, 5, 2);
}

/// A thermoelastic sheet with a wavy temperature, so that it moves.
fn elastic_program(thermal: &str, laws: &str) -> String {
    format!(
        r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel {{ lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, rho: 7800<kg/m³>, alpha: 12e-6<1/K>, t_ref: 293.15<K> }}
field u : Vector<m> @Edge over Sheet = (0, 0)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field temp : Scalar<K> @Cell over Sheet = 293.15<K> + 20<K> * sin(6.283185307179586 * x[0] / 1<m>)
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) over Sheet {{
    let thermal_stress : SymTensor<Pa> = {thermal}
    {laws}
}}
solve Test for 50<us> {{ timestep: fixed(dt: 5<us>) }}
"#
    )
}

const THERMAL: &str = "-2 * (m.lambda + m.lame_mu) * m.alpha * (temp - m.t_ref) * I";
const KINEMATIC: &str = "d/dt(u) == v";
const MOMENTUM: &str = "d/dt(v) == div(sigma) / m.rho";

#[test]
fn the_elastic_program_under_test_runs() {
    let source = elastic_program(THERMAL, &format!("{KINEMATIC}\n    {MOMENTUM}"));
    let fields = outcome(&source, 8).unwrap();
    let displacement = &fields.iter().find(|(name, _)| name == "u").unwrap().1;
    assert!(displacement.iter().any(|&u| u != 0.0), "nothing moved");
}

#[test]
fn every_elasticity_term_changes_the_result_or_is_rejected() {
    let momentum = [
        "d/dt(v) == div(sigma) / m.rho + {k} * (0, 1)<m/s^2>",
        "d/dt(v) == {k} * div(sigma) / m.rho",
        "d/dt(v) == -div(sigma) * {k} / m.rho",
        "d/dt(v) == div(sigma) / ({k} * m.rho)",
        "d/dt(v) == div(sigma) / m.rho - {k} * v / 1<s>",
        "d/dt(v) == div(sigma) / m.rho + {k} * u / 1<s^2>",
        "d/dt(v) * {k} == div(sigma) / m.rho",
        "{k} * m.rho * d/dt(v) == div(sigma)",
    ];
    let kinematic = [
        "d/dt(u) == {k} * v",
        "d/dt(u) == v + {k} * u / 1<s>",
        "{k} * d/dt(u) == v",
    ];
    let extra = [
        "d/dt(temp) == {k}<K/s>",
        "sigma == {k} * sigma",
        "d/dt(v) == {k} * (0, 1)<m/s^2>",
    ];
    let thermal = [
        "-{k} * (m.lambda + m.lame_mu) * m.alpha * (temp - m.t_ref) * I",
        "-2 * ({k} * m.lambda + m.lame_mu) * m.alpha * (temp - m.t_ref) * I",
        "-2 * (m.lambda + m.lame_mu) * {k} * m.alpha * (temp - m.t_ref) * I",
        "-2 * (m.lambda + m.lame_mu) * m.alpha * (temp - {k} * m.t_ref) * I",
        "{k}<Pa> * I - 2 * (m.lambda + m.lame_mu) * m.alpha * (temp - m.t_ref) * I",
    ];
    let mut cases = Vec::new();
    for law in momentum {
        cases.push((
            law,
            elastic_program(THERMAL, &format!("{KINEMATIC}\n    {law}")),
        ));
    }
    for law in kinematic {
        cases.push((
            law,
            elastic_program(THERMAL, &format!("{law}\n    {MOMENTUM}")),
        ));
    }
    for law in extra {
        let laws = format!("{KINEMATIC}\n    {MOMENTUM}\n    {law}");
        cases.push((law, elastic_program(THERMAL, &laws)));
    }
    for stress in thermal {
        let laws = format!("{KINEMATIC}\n    {MOMENTUM}");
        cases.push((stress, elastic_program(stress, &laws)));
    }
    check(&cases, 8, 2, 3);
}
