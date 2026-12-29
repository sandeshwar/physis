//! DAE classification with explicit algebraic elimination, and tensor
//! classification with isotropic-elasticity dispatch.
use physis_equations::tensor::Elasticity2d;
use physis_equations::{Program, TensorClassification, compile, run};
use physis_syntax::parse;

fn plan(src: &str, cells: usize) -> Program {
    compile(&parse(src).unwrap(), Some(cells)).unwrap_or_else(|e| panic!("{e}\n{src}"))
}

fn compile_err(src: &str) -> physis_equations::Error {
    compile(&parse(src).unwrap(), Some(2)).unwrap_err()
}

/// `z = 1 - t` (per second), `y' = -z`, `y(0) = 0`, so analytically
/// `y(t) = -t + t^2/2` and `y(1) = -0.5`.
const DAE: &str = r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 0<1>
field z : Scalar<1/s> @Cell over Plate = 1<1/s>
law Diff() over Plate { d/dt(y) == -z }
law Alg() over Plate { z == (1 - t / 1<s>) * 1<1/s> }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#;

#[test]
fn explicit_algebraic_law_is_eliminated_and_integrates_analytically() {
    let p = plan(DAE, 2);
    assert_eq!(p.algebraic_eliminated(), ["z"]);
    // The eliminated field leaves no state slot or solution entry.
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["y"]);
    assert_eq!(p.tensor_classification(), &TensorClassification::None);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 1000);
    assert_eq!(s.values.len(), 1);
    for &y in &s.values[0] {
        assert!((y + 0.5).abs() < 1e-9, "y(1) = {y}, analytic -0.5");
    }
}

#[test]
fn reversed_orientation_zero_minus_expression_also_eliminates() {
    let src = DAE.replace(
        "z == (1 - t / 1<s>) * 1<1/s>",
        "0<1/s> == z - (1 - t / 1<s>) * 1<1/s>",
    );
    let p = plan(&src, 2);
    assert_eq!(p.algebraic_eliminated(), ["z"]);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    for &y in &s.values[0] {
        assert!((y + 0.5).abs() < 1e-9, "y(1) = {y}, analytic -0.5");
    }
}

#[test]
fn dependent_algebraic_chain_eliminates_in_dependency_order() {
    // z2 = z1 + 1/s with z1 = 1/s - t/s^2 gives z2 = (2 - t)/s and
    // y' = -z2, y(0) = 0, hence y(1) = -(2 - 1/2) = -1.5.
    let p = plan(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 0<1>
field z1 : Scalar<1/s> @Cell over Plate = 1<1/s>
field z2 : Scalar<1/s> @Cell over Plate = 2<1/s>
law Diff() over Plate { d/dt(y) == -z2 }
law Alg2() over Plate { z2 == z1 + 1<1/s> }
law Alg1() over Plate { z1 == (1 - t / 1<s>) * 1<1/s> }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
        2,
    );
    assert_eq!(p.algebraic_eliminated(), ["z1", "z2"]);
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["y"]);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    for &y in &s.values[0] {
        assert!((y + 1.5).abs() < 1e-9, "y(1) = {y}, analytic -1.5");
    }
}

#[test]
fn nonlinear_algebraic_law_is_a_compile_error_naming_the_law() {
    let err = compile_err(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 1<1>
field z : Scalar<1> @Cell over Plate = 1<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg() over Plate { z * z == y }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
    );
    assert!(err.message.contains("Alg"), "{}", err.message);
    assert!(
        err.message
            .contains("algebraic law is not explicitly solvable"),
        "{}",
        err.message
    );
    assert!(
        err.message
            .contains("physis_equations::dae::solve_semi_explicit"),
        "{}",
        err.message
    );
}

#[test]
fn ordinary_ode_program_classification_is_unchanged() {
    let p = plan(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1)]
field y : Scalar<1> @Cell over Plate = 1<1>
law Diff() over Plate { d/dt(y) == -y / 1<s> }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
        2,
    );
    assert!(p.algebraic_eliminated().is_empty());
    assert_eq!(p.tensor_classification(), &TensorClassification::None);
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["y"]);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    for &y in &s.values[0] {
        assert!((y - (-1.0_f64).exp()).abs() < 1e-6, "y(1) = {y}");
    }
}

/// Thermal-plume style momentum law with a declared stress field and a
/// symmetric-gradient `let`, but no Lame parameters: `TensorLaw` only.
const TENSOR_LAW: &str = r#"
domain Chamber : Volume2D<m> [box: (0..1, 0..1)]
material Air { rho0: 1.204<kg/m³>, mu: 1.825e-5<Pa*s> }
field v : Vector<m/s> @Edge over Chamber = (0, 0)<m/s>
field p : Scalar<Pa> @Cell over Chamber = 101325<Pa>
field sigma : SymTensor<Pa> over Chamber
law FluidMomentum(m: Air) over Chamber {
    let tau : SymTensor<Pa> = -p * I + m.mu * (grad(v) + transpose(grad(v)))
    d/dt(v) == div(sigma) / m.rho0
}
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#;

#[test]
fn tensor_field_and_sigma_law_classify_as_tensor_law() {
    let p = plan(TENSOR_LAW, 2);
    assert_eq!(
        p.tensor_classification(),
        &TensorClassification::TensorLaw {
            fields: vec!["sigma".to_owned()]
        }
    );
    assert!(p.algebraic_eliminated().is_empty());
    // Execution of a non-isotropic tensor law is an explicit error, not a
    // silent finite-volume approximation.
    let err = run(&p, None, |_, _, _| Ok(())).unwrap_err();
    assert!(err.contains("TensorLaw"), "{err}");
    assert!(
        err.contains("physis_equations::tensor::Elasticity2d"),
        "{err}"
    );
}

/// Accepted Lame parameter names: flat `lambda` (Pa) and `lame_mu` (Pa;
/// `mu` alone is reserved by the checker for viscosity). Constant
/// displacement and zero velocity are the supported initial forms, so the
/// exact solution is this rigid translation with zero stress.
const ISOTROPIC: &str = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel { lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, rho: 7800<kg/m³> }
field u : Vector<m> @Edge over Sheet = (0.1, -0.05)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) over Sheet {
    d/dt(u) == v
    d/dt(v) == div(sigma) / m.rho
}
solve Test for 0.01<s> { timestep: fixed(dt: 1<ms>) }
"#;

#[test]
fn isotropic_elasticity_classifies_and_matches_library_reference() {
    let p = plan(ISOTROPIC, 4);
    assert_eq!(
        p.tensor_classification(),
        &TensorClassification::IsotropicElasticity2d {
            lambda: 1e11,
            mu: 5e10
        }
    );
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["u", "v", "sigma"]);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 10);
    assert_eq!(s.steps, p.total_steps());
    // Direct library reference on the same grid, step and initial state.
    // Ordering: displacement entry [ux, uy] and stress entry
    // [sxx, syy, sxy] per node, x-fastest.
    let mut reference = Elasticity2d::new(4, 4, 0.25, 0.25, 7800.0, 1e11, 5e10);
    reference.set_displacement(|_, _| [0.1, -0.05]);
    for _ in 0..10 {
        reference.step(0.001);
    }
    let flat_u: Vec<f64> = reference
        .displacement()
        .iter()
        .flat_map(|u| [u[0], u[1]])
        .collect();
    assert_eq!(s.values[0], flat_u);
    let mut flat_sigma = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            let sigma = reference.stress(i, j);
            flat_sigma.extend([sigma[0][0], sigma[1][1], sigma[0][1]]);
        }
    }
    assert_eq!(s.values[2].len(), flat_sigma.len());
    for (actual, expected) in s.values[2].iter().zip(&flat_sigma) {
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }
}

#[test]
fn isotropic_nonconstant_displacement_init_is_a_compile_error() {
    let src = ISOTROPIC.replace("(0.1, -0.05)<m>", "(x[0], 0 * 1<m>)");
    let err = compile_err(&src);
    assert!(
        err.message.contains("unsupported initial form"),
        "{}",
        err.message
    );
    assert!(err.message.contains("'u'"), "{}", err.message);
}

#[test]
fn isotropic_nonzero_velocity_init_is_a_compile_error() {
    let src = ISOTROPIC.replace("(0, 0)<m/s>", "(1, 0)<m/s>");
    let err = compile_err(&src);
    assert!(
        err.message.contains("unsupported initial form"),
        "{}",
        err.message
    );
    assert!(err.message.contains("'v'"), "{}", err.message);
}
