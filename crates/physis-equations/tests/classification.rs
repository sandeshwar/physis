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

/// `z^2 = y` (positive branch `z = sqrt(y)`) with `y' = -z`, `y(0) = 1`
/// gives `sqrt(y) = 1 - t/2`, i.e. `y(t) = (1 - t/2)^2` and `y(1) = 0.25`.
/// The declared `z` initial value (3) is inconsistent with the constraint
/// at `t = 0`, so this also exercises consistent initialization.
#[test]
fn nonlinear_pointwise_algebraic_law_solves_in_loop() {
    let p = plan(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 1<1>
field z : Scalar<1> @Cell over Plate = 3<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg() over Plate { z * z == y }
solve Test for 1<s> { timestep: fixed(dt: 0.0001<s>) }
"#,
        2,
    );
    assert_eq!(p.dae_pointwise(), ["z"]);
    assert!(p.algebraic_eliminated().is_empty());
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["y", "z"]);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 10000);
    assert_eq!(s.values.len(), 2);
    for &y in &s.values[0] {
        assert!((y - 0.25).abs() < 1e-6, "y(1) = {y}, analytic 0.25");
    }
    for &z in &s.values[1] {
        assert!((z - 0.5).abs() < 1e-6, "z(1) = {z}, analytic 0.5");
    }
}

/// Coupled two-field pointwise system `a^2 = y`, `b^2 = a^2` (positive
/// branches, so `b = a`) driven by `y' = -a`: `a = 1 - t/2` and
/// `y = (1 - t/2)^2`. At `t = 1`: `y = 0.25`, `a = b = 0.5`. The second
/// law depends on the first algebraic field, so the per-cell Newton
/// system is genuinely coupled across the two fields.
#[test]
fn coupled_two_field_pointwise_algebraic_laws_solve_in_loop() {
    let p = plan(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 1<1>
field a : Scalar<1> @Cell over Plate = 3<1>
field b : Scalar<1> @Cell over Plate = 3<1>
law Diff() over Plate { d/dt(y) == -a / 1<s> }
law AlgA() over Plate { a * a == y }
law AlgB() over Plate { b * b == a * a }
solve Test for 1<s> { timestep: fixed(dt: 0.0001<s>) }
"#,
        2,
    );
    assert_eq!(p.dae_pointwise(), ["a", "b"]);
    assert!(p.algebraic_eliminated().is_empty());
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["y", "a", "b"]);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 10000);
    for &y in &s.values[0] {
        assert!((y - 0.25).abs() < 1e-6, "y(1) = {y}, analytic 0.25");
    }
    for &a in &s.values[1] {
        assert!((a - 0.5).abs() < 1e-6, "a(1) = {a}, analytic 0.5");
    }
    for &b in &s.values[2] {
        assert!((b - 0.5).abs() < 1e-6, "b(1) = {b}, analytic 0.5");
    }
}

/// A nonlinear algebraic law whose expanded tree contains a spatial
/// operator is not pointwise: it stays a compile error directing the
/// caller to the library DAE solver.
#[test]
fn spatial_algebraic_law_is_a_compile_error_naming_the_law() {
    let err = compile_err(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 1<1>
field z : Scalar<1> @Cell over Plate = 1<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg() over Plate { z * z == div(grad(y)) * 1<m^2> }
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

/// Accepted thermoelastic pattern (documented on `TensorClassification`):
/// the flat material binding provides `alpha` (1/K) and `t_ref` (K)
/// alongside `lambda`/`lame_mu`, and a `SymTensor` stress statement
/// mentions the kelvin scalar field `temp`. Zero displacement on the
/// periodic grid with a uniform 20 K rise above `t_ref` is fully
/// constrained, so the stress is hydrostatic compressive (below).
const THERMO: &str = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel { lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, rho: 7800<kg/m³>, alpha: 12e-6<1/K>, t_ref: 293.15<K> }
field u : Vector<m> @Edge over Sheet = (0, 0)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field temp : Scalar<K> @Cell over Sheet = 313.15<K>
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) over Sheet {
    let thermal_stress : SymTensor<Pa> = -2 * (m.lambda + m.lame_mu) * m.alpha * (temp - m.t_ref) * I
    d/dt(u) == v
    d/dt(v) == div(sigma) / m.rho
}
solve Test for 0.01<s> { timestep: fixed(dt: 1<ms>) }
"#;

#[test]
fn thermoelastic_classifies_and_constrained_rise_is_hydrostatic() {
    let p = plan(THERMO, 4);
    assert_eq!(
        p.tensor_classification(),
        &TensorClassification::ThermoElastic2d {
            lambda: 1e11,
            mu: 5e10,
            alpha: 12e-6
        }
    );
    assert_eq!(
        p.field_names().collect::<Vec<_>>(),
        ["u", "v", "temp", "sigma"]
    );
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 10);
    // Temperature is frozen at its declared initial values during dispatch.
    assert_eq!(s.values[2], vec![313.15; 16]);
    // Uniform thermal stress has zero divergence: nothing moves.
    assert!(
        s.values[0].iter().all(|&x| x == 0.0),
        "u drifted: {:?}",
        s.values[0]
    );
    assert!(
        s.values[1].iter().all(|&x| x == 0.0),
        "v drifted: {:?}",
        s.values[1]
    );
    // eps_el = -alpha*dT*I, tr(eps_el) = -2*alpha*dT, hence
    // sigma_ii = -2*(lambda+mu)*alpha*dT and sigma_xy = 0.
    let expected = -2.0 * (1e11_f64 + 5e10) * 12e-6 * (313.15 - 293.15);
    for triple in s.values[3].chunks_exact(3) {
        assert!(
            (triple[0] - expected).abs() < 1e-6 * expected.abs(),
            "sxx {} vs {expected}",
            triple[0]
        );
        assert!(
            (triple[1] - expected).abs() < 1e-6 * expected.abs(),
            "syy {} vs {expected}",
            triple[1]
        );
        assert_eq!(triple[2], 0.0);
    }
    // Bitwise agreement with the direct library reference on the same grid.
    let mut reference = Elasticity2d::new(4, 4, 0.25, 0.25, 7800.0, 1e11, 5e10);
    reference.set_thermal_expansion(12e-6, 293.15);
    reference.set_temperature(&[313.15; 16]);
    for _ in 0..10 {
        reference.step(0.001);
    }
    let mut flat_sigma = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            let sigma = reference.stress(i, j);
            flat_sigma.extend([sigma[0][0], sigma[1][1], sigma[0][1]]);
        }
    }
    assert_eq!(s.values[3], flat_sigma);
}

#[test]
fn thermoelastic_without_alpha_binding_classifies_as_plain_isotropic() {
    // Same temperature-mentioning stress statement, but the coefficient is
    // a literal rather than an `alpha`/`thermal_expansion` binding: the
    // documented pattern requires the binding, so plain isotropic remains.
    let src = THERMO
        .replace(", alpha: 12e-6<1/K>", "")
        .replace("m.alpha", "12e-6<1/K>");
    let p = plan(&src, 4);
    assert_eq!(
        p.tensor_classification(),
        &TensorClassification::IsotropicElasticity2d {
            lambda: 1e11,
            mu: 5e10
        }
    );
}

#[test]
fn thermoelastic_zero_alpha_matches_plain_isotropic_bitwise() {
    let plain_src = THERMO
        .replace(", alpha: 12e-6<1/K>, t_ref: 293.15<K>", "")
        .replace("field temp : Scalar<K> @Cell over Sheet = 313.15<K>\n", "")
        .replace(
            "    let thermal_stress : SymTensor<Pa> = -2 * (m.lambda + m.lame_mu) * m.alpha * (temp - m.t_ref) * I\n",
            "",
        );
    let plain = plan(&plain_src, 4);
    assert_eq!(
        plain.tensor_classification(),
        &TensorClassification::IsotropicElasticity2d {
            lambda: 1e11,
            mu: 5e10
        }
    );
    let zero = plan(&THERMO.replace("alpha: 12e-6<1/K>", "alpha: 0<1/K>"), 4);
    assert_eq!(
        zero.tensor_classification(),
        &TensorClassification::ThermoElastic2d {
            lambda: 1e11,
            mu: 5e10,
            alpha: 0.0
        }
    );
    let (sz, sp) = (
        run(&zero, None, |_, _, _| Ok(())).unwrap(),
        run(&plain, None, |_, _, _| Ok(())).unwrap(),
    );
    let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&sz.values[0]), bits(&sp.values[0]), "displacement");
    assert_eq!(bits(&sz.values[1]), bits(&sp.values[1]), "velocity");
    assert_eq!(bits(&sz.values[3]), bits(&sp.values[2]), "stress");
}
/// Spatially-coupled Helmholtz law with constant forcing: `z` solves
/// `(I - a*L_h) z = 1`, whose uniform solution is `z = 1` (the discrete
/// Laplacian of a constant field is zero), so `y' = -z` with `y(0) = 2`
/// gives `y(1) = 1`. The declared `z` initial value (0) is inconsistent,
/// so this also exercises consistent initialization of the CG solve.
#[test]
fn spatial_algebraic_uniform_forcing_integrates_analytically() {
    let p = plan(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 2<1>
field z : Scalar<1> @Cell over Plate = 0<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg() over Plate { z == 0.01<m^2> * div(grad(z)) + 1<1> }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
        4,
    );
    let sp = p.dae_spatial().expect("spatial algebraic law");
    assert_eq!(sp.field, "z");
    assert!((sp.lap_coeff - 0.01).abs() < 1e-15, "{}", sp.lap_coeff);
    assert_eq!(sp.dim, 2);
    assert_eq!(sp.shape, [4, 4, 1]);
    assert_eq!(sp.spacing, [0.25, 0.25, 1.0]);
    assert!(!sp.periodic);
    assert!(p.dae_pointwise().is_empty());
    assert!(p.algebraic_eliminated().is_empty());
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["y", "z"]);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 1000);
    for &y in &s.values[0] {
        assert!((y - 1.0).abs() < 1e-9, "y(1) = {y}, analytic 1");
    }
    for &z in &s.values[1] {
        assert!((z - 1.0).abs() < 1e-9, "z(1) = {z}, analytic 1");
    }
}

/// The same law in the rearranged zero form `0 == a*div(grad(z)) + 1 - z`
/// normalizes to the identical canonical residual and integrates
/// identically.
#[test]
fn spatial_algebraic_rearranged_zero_form_classifies_the_same() {
    let p = plan(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 2<1>
field z : Scalar<1> @Cell over Plate = 0<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg() over Plate { 0<1> == 0.01<m^2> * div(grad(z)) + 1<1> - z }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
        4,
    );
    let sp = p.dae_spatial().expect("spatial algebraic law");
    assert_eq!(sp.field, "z");
    assert!((sp.lap_coeff - 0.01).abs() < 1e-15, "{}", sp.lap_coeff);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    for &y in &s.values[0] {
        assert!((y - 1.0).abs() < 1e-9, "y(1) = {y}, analytic 1");
    }
}

/// Manufactured discrete mode: periodic grid, `y0 = sin(2*pi*x) sin(2*pi*y)`,
/// `z == m.a * div(grad(z)) + y` (coefficient from a material parameter),
/// `y' = -z`. The sampled sine is an exact eigenfunction of the periodic
/// discrete Laplacian `L_h` with per-axis eigenvalue
/// `(2 - 2 cos(2 pi h)) / h^2`, so each stage solve scales the mode by
/// `1 / (1 + a*lambda_h)` and `y` decays at the single rate
/// `1 / (1 + a*lambda_h)`. The assertion is against that discrete
/// analytic solution (the continuous rate `1 / (1 + a*2*(2 pi)^2)`
/// differs at O(h^2) on this grid); `a` is read back through the
/// `dae_spatial` getter.
#[test]
fn spatial_algebraic_manufactured_mode_matches_discrete_analytic() {
    let n = 12_usize;
    let p = plan(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Coat { a: 0.01<m^2> }
field y : Scalar<1> @Cell over Plate = sin(6.283185307179586 * x[0] / 1<m>) * sin(6.283185307179586 * x[1] / 1<m>)
field z : Scalar<1> @Cell over Plate = 0<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg(m: Coat) over Plate { z == m.a * div(grad(z)) + y }
solve Test for 1<s> { timestep: fixed(dt: 0.5<ms>) }
"#,
        n,
    );
    let sp = p.dae_spatial().expect("spatial algebraic law");
    assert_eq!(sp.field, "z");
    assert!((sp.lap_coeff - 0.01).abs() < 1e-15, "{}", sp.lap_coeff);
    assert!(sp.periodic);
    assert_eq!(sp.shape, [n, n, 1]);
    let h = 1.0 / n as f64;
    let lambda_axis = (2.0 - 2.0 * (2.0 * std::f64::consts::PI * h).cos()) / (h * h);
    let lambda_h = 2.0 * lambda_axis;
    let rate = 1.0 / (1.0 + sp.lap_coeff * lambda_h);
    let amp_y = (-rate).exp();
    let amp_z = amp_y / (1.0 + sp.lap_coeff * lambda_h);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 2000);
    for j in 0..n {
        for i in 0..n {
            let cell = j * n + i;
            let x = (i as f64 + 0.5) * h;
            let yy = (j as f64 + 0.5) * h;
            let mode =
                (2.0 * std::f64::consts::PI * x).sin() * (2.0 * std::f64::consts::PI * yy).sin();
            let y = s.values[0][cell];
            let z = s.values[1][cell];
            assert!(
                (y - amp_y * mode).abs() < 1e-6,
                "y cell {cell} = {y}, analytic {}",
                amp_y * mode
            );
            assert!(
                (z - amp_z * mode).abs() < 1e-6,
                "z cell {cell} = {z}, analytic {}",
                amp_z * mode
            );
        }
    }
}

/// A nonlinear spatial algebraic law (`z * div(grad(z))`) is not
/// Helmholtz-linear in `z`: it keeps the compile error directing the
/// caller to the library DAE solver.
#[test]
fn nonlinear_spatial_algebraic_law_is_a_compile_error() {
    let err = compile_err(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: no_flux]
field y : Scalar<1> @Cell over Plate = 1<1>
field z : Scalar<1> @Cell over Plate = 1<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law Alg() over Plate { z == y + z * div(grad(z)) * 1<m^2> }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
    );
    assert!(err.message.contains("Alg"), "{}", err.message);
    assert!(
        err.message
            .contains("physis_equations::dae::solve_semi_explicit"),
        "{}",
        err.message
    );
}

/// Two coupled spatial algebraic fields exceed the single-field slice:
/// the pair keeps the compile error directing the caller to the library
/// DAE solver.
#[test]
fn coupled_spatial_algebraic_fields_are_a_compile_error() {
    let err = compile_err(
        r#"
domain Plate : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
field y : Scalar<1> @Cell over Plate = 1<1>
field z : Scalar<1> @Cell over Plate = 1<1>
field w : Scalar<1> @Cell over Plate = 1<1>
law Diff() over Plate { d/dt(y) == -z / 1<s> }
law AlgZ() over Plate { z == 0.01<m^2> * div(grad(z)) + w }
law AlgW() over Plate { w == 0.01<m^2> * div(grad(w)) + y }
solve Test for 1<s> { timestep: fixed(dt: 1<ms>) }
"#,
    );
    assert!(
        err.message
            .contains("physis_equations::dae::solve_semi_explicit"),
        "{}",
        err.message
    );
}

/// Accepted anisotropic pattern: the isotropic structural pattern, but
/// the flat material binding provides Voigt coefficients `c11`..`c26`
/// (Pa) instead of Lame parameters. Packed order is
/// `[C11, C22, C12, C66, C16, C26]`; the matrix scaled by 1e10 is
/// [[22, 9, 1], [9, 18, 0.5], [1, 0.5, 6]] (minors 22, 315, 1870 > 0).
const ANISOTROPIC: &str = r#"
domain Sheet : Volume2D<m> [box: (0..1, 0..1), boundary: periodic]
material Steel { c11: 2.2e11<Pa>, c22: 1.8e11<Pa>, c12: 0.9e11<Pa>, c66: 0.6e11<Pa>, c16: 1e10<Pa>, c26: 5e9<Pa>, rho: 7800<kg/m³> }
field u : Vector<m> @Edge over Sheet = (0.1, -0.05)<m>
field v : Vector<m/s> @Edge over Sheet = (0, 0)<m/s>
field sigma : SymTensor<Pa> over Sheet
law Motion(m: Steel) {
    d/dt(u) == v
    d/dt(v) == div(sigma) / m.rho
}
solve Test for 0.01<s> { timestep: fixed(dt: 1<ms>) }
"#;

#[test]
fn anisotropic_elasticity_classifies_with_packed_voigt_coefficients() {
    let p = plan(ANISOTROPIC, 4);
    assert_eq!(
        p.tensor_classification(),
        &TensorClassification::AnisotropicElasticity2d {
            c: [2.2e11, 1.8e11, 0.9e11, 0.6e11, 1e10, 5e9]
        }
    );
    assert_eq!(p.field_names().collect::<Vec<_>>(), ["u", "v", "sigma"]);
}

#[test]
fn anisotropic_without_c16_c26_defaults_couplings_to_zero() {
    let src = ANISOTROPIC.replace(", c16: 1e10<Pa>, c26: 5e9<Pa>", "");
    let p = plan(&src, 4);
    assert_eq!(
        p.tensor_classification(),
        &TensorClassification::AnisotropicElasticity2d {
            c: [2.2e11, 1.8e11, 0.9e11, 0.6e11, 0.0, 0.0]
        }
    );
}

#[test]
fn anisotropic_execution_matches_direct_stiffness_reference() {
    let p = plan(ANISOTROPIC, 4);
    let s = run(&p, None, |_, _, _| Ok(())).unwrap();
    assert_eq!(s.steps, 10);
    assert_eq!(s.steps, p.total_steps());
    // Direct library reference seeded exactly as the dispatch seeds it:
    // isotropic part (C12, C66) in the constructor plus the Voigt matrix.
    let stiffness = [
        [2.2e11, 0.9e11, 1e10],
        [0.9e11, 1.8e11, 5e9],
        [1e10, 5e9, 0.6e11],
    ];
    let mut reference = Elasticity2d::new(4, 4, 0.25, 0.25, 7800.0, 0.9e11, 0.6e11)
        .with_stiffness_matrix(&stiffness)
        .unwrap();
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
    let flat_v: Vec<f64> = reference
        .velocity()
        .iter()
        .flat_map(|v| [v[0], v[1]])
        .collect();
    assert_eq!(s.values[1], flat_v);
    let mut flat_sigma = Vec::new();
    for j in 0..4 {
        for i in 0..4 {
            let sigma = reference.stress(i, j);
            flat_sigma.extend([sigma[0][0], sigma[1][1], sigma[0][1]]);
        }
    }
    assert_eq!(s.values[2], flat_sigma);
}

#[test]
fn both_lame_and_voigt_bindings_are_an_ambiguous_compile_error() {
    let src = ANISOTROPIC.replace(
        "c11: 2.2e11<Pa>",
        "lambda: 1e11<Pa>, lame_mu: 5e10<Pa>, c11: 2.2e11<Pa>",
    );
    let err = compile_err(&src);
    assert!(
        err.message.contains("ambiguous stiffness"),
        "{}",
        err.message
    );
}

#[test]
fn alpha_with_voigt_bindings_is_a_compile_error() {
    // Anisotropic thermoelasticity is not dispatched: alpha alongside
    // the c.. coefficients must be an explicit error, not silently
    // ignored thermal expansion.
    let src = ANISOTROPIC.replace(
        ", rho: 7800<kg/m³> }",
        ", rho: 7800<kg/m³>, alpha: 12e-6<1/K> }",
    );
    let err = compile_err(&src);
    assert!(err.message.contains("alpha"), "{}", err.message);
    assert!(err.message.contains("thermoelastic"), "{}", err.message);
}

#[test]
fn indefinite_voigt_stiffness_is_a_compile_error() {
    let src = ANISOTROPIC.replace("c12: 0.9e11<Pa>", "c12: 9e11<Pa>");
    let err = compile_err(&src);
    assert!(err.message.contains("positive definite"), "{}", err.message);
}
