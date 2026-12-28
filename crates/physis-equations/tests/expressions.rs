//! The compiler and runtime agree on physical units, field slots, and the
//! location at which an expression is evaluated.
use physis_equations::{Program, Solution, compile, run};
use physis_syntax::parse;

fn program(source: &str) -> Program {
    let items = parse(source).expect("valid module syntax");
    compile(&items, Some(4)).unwrap_or_else(|e| panic!("{e}\n{source}"))
}

fn two_steps(source: &str) -> Solution {
    let result = run(&program(source), Some(2), |_, _, _| Ok(())).unwrap();
    assert_eq!(result.steps, 2);
    result
}

fn rejected(source: &str, detail: &str) {
    let items = parse(source).expect("valid module syntax");
    let err = compile(&items, Some(4)).unwrap_err();
    assert!(err.message.contains(detail), "{err} (expected {detail})");
    assert!(err.span.start < err.span.end && source.get(err.span.start..err.span.end).is_some());
}

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-12, "{actual} vs {expected}");
}

const DIFFUSION: &str = r#"
domain Slab : Volume3D<cm> [box: (0..100, 0..100, 0..100), boundary: no_flux]
material Rock {
    phase Solid { diffusivity: 100<cm²/s> }
}
function current(a: Scalar<m²/s>, q: Scalar<m>) = a * grad(q)
field u : Scalar<cm> @Cell over Slab = x[2]
law Smooth(m: Rock) over Slab {
    let D : Scalar<m²/s> = m.Solid.diffusivity * (1 + x[2] / 1<m>)
    let flux = current(D, u)
    d/dt(u) == div(flux)
}
solve Settle for 3<s> { timestep: fixed(dt: 100<ms>) }
"#;

#[test]
fn material_alias_and_flux_function_produce_variable_face_conductivities() {
    let result = two_steps(DIFFUSION);
    close(result.time, 0.2);
    close(result.initial_integrals[0], 0.5);
    // Reference on the four z layers. Equal in-plane temperatures imply
    // zero flux on every x and y face, and end faces are insulated.
    let z = [0.125, 0.375, 0.625, 0.875];
    let diffusivity = z.map(|z| 0.01 * (1. + z));
    let euler = |u: [f64; 4]| {
        let mut next = u;
        for i in 0..3 {
            let face = 2. / (1. / diffusivity[i] + 1. / diffusivity[i + 1]);
            let transfer = 0.1 * face * (u[i + 1] - u[i]) / 0.25f64.powi(2);
            next[i] += transfer;
            next[i + 1] -= transfer;
        }
        next
    };
    let mut expected = z;
    for _ in 0..2 {
        let predicted = euler(euler(expected));
        expected = std::array::from_fn(|i| (expected[i] + predicted[i]) / 2.);
    }
    for (layer, cells) in result.values[0].chunks_exact(16).enumerate() {
        for value in cells {
            close(*value, expected[layer]);
        }
    }
    close(result.values[0].iter().sum::<f64>() / 64., 0.5);
}

const ADVECTION: &str = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
field speed : Vector<cm/s> @Edge over Sheet = (x[1] / 1<s>, 0)
field a : Scalar<m> @Cell over Sheet = x[0]
field b : Scalar<m> @Cell over Sheet = x[0]
law Sweep over Sheet {
    let v = speed / 2
    ∂a/∂t == -div(v * a)
    ∂b/∂t + v · ∇b == 0<m/s>
}
solve Tick for 1<s> { timestep: fixed(dt: 0.25<s>) }
"#;

#[test]
fn coordinate_dependent_velocity_transports_each_periodic_row_at_its_own_rate() {
    let result = two_steps(ADVECTION);
    for row in 0..4 {
        let c = (row as f64 + 0.5) / 8.;
        // Combine the two upwind Euler stages into the RK2 stencil.
        let mut expected = [0.125, 0.375, 0.625, 0.875];
        for _ in 0..2 {
            expected = std::array::from_fn(|i| {
                (1. - c + 0.5 * c * c) * expected[i]
                    + c * (1. - c) * expected[(i + 3) % 4]
                    + 0.5 * c * c * expected[(i + 2) % 4]
            });
        }
        for (col, &reference) in expected.iter().enumerate() {
            for field in &result.values {
                close(field[4 * row + col], reference);
            }
        }
    }
}

const SOURCE: &str = r#"
domain Plane : Volume2D<m> [box: (-1..1, 0..1)]
material Drive { acceleration: (30, -20)<cm/s²> }
function increase(a: Scalar<m/s²>, duration: Scalar<s>) = a * duration
field h : Scalar<cm> @Cell over Plane = -10
law Rise(p: Drive) over Plane {
    let rate = increase(p.acceleration[0], t)
    ∂h/∂t == rate + max(x[0], 0<m>) / 1<s>
}
solve Heights for 5<s> { timestep: fixed(dt: 250<ms>) }
"#;

#[test]
fn signed_initial_literal_vector_member_and_time_forcing_are_scaled_once() {
    let result = two_steps(SOURCE);
    close(result.initial_integrals[0], -0.2);
    close(result.time, 0.5);
    for (i, &value) in result.values[0].iter().enumerate() {
        let x = ((i % 4) as f64 + 0.5) * 0.5 - 1.;
        close(
            value,
            -0.1 + 0.15 * result.time.powi(2) + x.max(0.) * result.time,
        );
    }
}

#[test]
fn invalid_dimensions_and_bad_components_are_diagnosed_before_stepping() {
    rejected(&DIFFUSION.replace("100<cm²/s>", "100<cm/s>"), "dimension");
    rejected(&SOURCE.replace("= -10", "= 2<s>"), "dimension");
    rejected(&ADVECTION.replace("x[1] / 1<s>", "x[1]"), "dimension");
    rejected(
        &SOURCE.replace("acceleration[0]", "acceleration[2]"),
        "out of bounds",
    );
    rejected(
        &ADVECTION.replace("(x[1] / 1<s>, 0)", "(0, 0, 0)"),
        "2 vector components",
    );
    rejected(&DIFFUSION.replace("x[2]", "x[3]"), "out of bounds");
}

#[test]
fn cyclic_velocity_and_invalid_constant_subexpressions_are_rejected() {
    rejected(&ADVECTION.replace("(x[1] / 1<s>, 0)", "speed"), "recursive");
    rejected(&SOURCE.replace("1<s>", "0<s>"), "division by zero");
    rejected(&SOURCE.replace("0<m>", "sqrt(-1) * 1<m>"), "non-finite");
}
