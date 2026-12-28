//! Term-level acceptance tests: operator rules, simplification and the
//! exterior-derivative identities.

use physis_core::{Dimension, parse_unit};
use physis_physir::calculus::{
    Form, Frame, Scope, Statics, Term, TermKind, check_forms, curl_of_grad, div_of_curl,
    grad_of_grad, simplify,
};
use physis_syntax::ast::{Expr, Item};
use physis_syntax::parse;

fn parse_items(source: &str) -> Vec<Item> {
    parse(source).unwrap_or_else(|errors| panic!("unexpected parse errors: {errors:#?}"))
}

fn dimension(text: &str) -> Dimension {
    *parse_unit(text).expect("test unit").dimension()
}

fn field(name: &str, unit: &str, marker: &str) -> Item {
    let ty = match marker {
        "Edge" => "Vector",
        "Face" => "Flux",
        "Symmetric2" => "SymTensor",
        _ => "Scalar",
    };
    let source = format!("field {name} : {ty}<{unit}> @{marker} over Tank\n");
    parse_items(&source).remove(0)
}

fn scalar_field(name: &str, unit: &str) -> Item {
    field(name, unit, "Cell")
}

fn law_expr(source: &str) -> Expr {
    let items = parse_items(source);
    match items.into_iter().next() {
        Some(Item::Law(law)) => match law.body.into_iter().next() {
            Some(physis_syntax::ast::Stmt::Equation { lhs, .. }) => lhs,
            other => panic!("expected one equation, found {other:?}"),
        },
        other => panic!("expected a law, found {other:?}"),
    }
}

#[test]
fn gradient_of_a_scalar_is_per_metre() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let gradient = scope
        .translate(&law_expr("law L over Tank { ∇T == 0<K/m> }"))
        .expect("grad of a scalar field");
    assert_eq!(gradient.form(), Form::Edge);
    assert_eq!(gradient.dimension(), dimension("K/m"));
    assert!(check_forms(&gradient).is_empty());
}

#[test]
fn divergence_of_velocity_is_per_second() {
    let items = [field("v", "m/s", "Edge")];
    let scope = Scope::from_items(&items);
    let divergence = scope
        .translate(&law_expr("law L over Tank { ∇ · v == 0<1/s> }"))
        .expect("div of a vector field");
    assert_eq!(divergence.form(), Form::Point);
    assert_eq!(divergence.dimension(), dimension("1/s"));
}

#[test]
fn a_marker_decides_the_form_of_an_unknown_type() {
    let item = parse_items("field q : Mystery @Face over Tank\n").remove(0);
    let scope = Scope::from_items(&[item]);
    let form = scope.symbol("q").expect("q is declared").statics.form;
    assert_eq!(form, Form::Face);
}

#[test]
fn a_cell_centred_scalar_remains_a_point_form() {
    let item = parse_items("field T : Scalar<K> @Cell over Tank\n").remove(0);
    let scope = Scope::from_items(&[item]);
    let form = scope.symbol("T").expect("T is declared").statics.form;
    assert_eq!(form, Form::Point);
}

#[test]
fn curl_of_grad_simplifies_to_zero() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let curl_grad = scope
        .translate(&law_expr("law L over Tank { ∇ × ∇T == 0<K/m²> }"))
        .expect("curl(grad(T))");
    assert_eq!(curl_grad.form(), Form::Face);
    assert_eq!(curl_grad.dimension(), dimension("K/m²"));

    let simplified = simplify(&curl_grad);
    assert!(simplified.is_zero(), "curl(grad(T)) must vanish");
    assert_eq!(simplified.form(), Form::Face);
    assert_eq!(simplified.dimension(), dimension("K/m²"));
    assert_eq!(
        simplified,
        curl_of_grad(&Term::symbol(
            "T",
            Statics::new(dimension("K"), Form::Point, Some(Frame::Eulerian))
        ))
    );
}

#[test]
fn div_of_curl_simplifies_to_zero() {
    let scope = Scope::from_items(&[field("v", "m/s", "Edge")]);
    let div_curl = scope
        .translate(&law_expr("law L over Tank { ∇ · ∇ × v == 0<1/(m*s)> }"))
        .expect("div(curl(v))");
    assert_eq!(div_curl.form(), Form::Cell);
    assert_eq!(div_curl.dimension(), dimension("1/(m·s)"));

    let simplified = simplify(&div_curl);
    assert!(simplified.is_zero());
    assert_eq!(simplified.form(), Form::Cell);
    assert_eq!(simplified.dimension(), dimension("1/(m·s)"));
    assert_eq!(
        simplified.dimension(),
        div_of_curl(&Term::symbol(
            "v",
            Statics::new(dimension("m/s"), Form::Edge, None)
        ))
        .dimension()
    );
}

#[test]
fn grad_of_grad_rule_returns_the_zero_two_form() {
    let potential = Term::symbol("phi", Statics::new(dimension("J/kg"), Form::Point, None));
    let zero = grad_of_grad(&potential);
    assert!(zero.is_zero());
    assert_eq!(zero.form(), Form::Face);
    assert_eq!(zero.dimension(), dimension("J/(kg·m²)"));
}

#[test]
fn grad_of_a_face_is_reported_not_panicked() {
    let items = [field("q", "W/m²", "Face")];
    let scope = Scope::from_items(&items);
    let error = scope
        .translate(&law_expr("law L over Tank { ∇q == 0<W/m³> }"))
        .expect_err("grad of a Face must be a diagnostic");
    assert!(error.message.contains("Face"), "{}", error.message);
    assert!(error.message.contains("div"), "{}", error.message);
}

#[test]
fn div_of_a_scalar_is_reported() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let error = scope
        .translate(&law_expr("law L over Tank { ∇ · T == 0<1/K> }"))
        .expect_err("div of a Point must be a diagnostic");
    assert!(error.message.contains("div of a Point"));
}

#[test]
fn unsupported_constructs_are_diagnostics() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let unsupported = law_expr("law L over Tank { teleport(T) == 0<K> }");
    let error = scope.translate(&unsupported).expect_err("unknown function");
    assert!(error.message.contains("teleport"), "{}", error.message);

    let comparison = law_expr("law L over Tank { (T < 1<K>) == 0<K> }");
    assert!(scope.translate(&comparison).is_err());
}

#[test]
fn literals_resolve_units_and_fold() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let expression = law_expr("law L over Tank { 20<cm> + 1.2<m> == 0<m> }");
    let term = scope.translate(&expression).expect("length sum");
    assert_eq!(term.dimension(), dimension("m"));
    let folded = simplify(&term);
    match folded.kind() {
        TermKind::Constant(quantity) => {
            let metres = quantity
                .to_unit(&parse_unit("m").expect("metre"))
                .expect("compatible lengths");
            assert!((metres.value() - 1.4).abs() < 1e-12, "{quantity}");
        }
        other => panic!("expected a folded length, found {other:?}"),
    }
}

#[test]
fn unknown_units_are_diagnostics() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let expression = law_expr("law L over Tank { 1<furlong> == 0<m> }");
    let error = scope.translate(&expression).expect_err("unknown unit");
    assert!(error.message.contains("furlong"), "{}", error.message);
}

#[test]
fn identities_and_canonical_order_are_applied() {
    let scope = Scope::from_items(&[scalar_field("a", "K"), scalar_field("b", "K")]);
    let sum = law_expr("law L over Tank { 0<K> + (1 * a) + b == 0<K> }");
    let term = scope.translate(&sum).expect("sum of two scalars");
    let simplified = simplify(&term);
    assert_eq!(
        simplified.to_string(),
        "(a + b)".to_string(),
        "zero and one identities are removed in canonical order"
    );

    let reversed = simplify(
        &scope
            .translate(&law_expr("law L over Tank { b + a == 0<K> }"))
            .expect("sum of two scalars"),
    );
    assert_eq!(simplified, reversed);
}

#[test]
fn double_negation_cancels_and_distribution_expands() {
    let scope = Scope::from_items(&[
        scalar_field("a", "K"),
        scalar_field("b", "K"),
        scalar_field("w", "J/K"),
    ]);
    let negated = scope
        .translate(&law_expr("law L over Tank { -(-a) == 0<K> }"))
        .expect("double negation");
    assert_eq!(simplify(&negated).to_string(), "a");

    let distributed = scope
        .translate(&law_expr("law L over Tank { w * (a + b) == 0<J> }"))
        .expect("product over a sum");
    let simplified = simplify(&distributed);
    match simplified.kind() {
        TermKind::Sum(terms) => assert_eq!(terms.len(), 2, "{simplified}"),
        other => panic!("expected a distributed sum, found {other:?}"),
    }
}

#[test]
fn simplification_is_idempotent() {
    let scope = Scope::from_items(&[field("v", "m/s", "Edge"), scalar_field("T", "K")]);
    let expression = law_expr("law L over Tank { 2 * (T + T) + 3<K> == 0<K> }");
    let term = scope.translate(&expression).expect("mixed sum");
    let once = simplify(&term);
    assert_eq!(once, simplify(&once));
}

#[test]
fn simplify_does_not_panic_on_large_nesting() {
    let mut term = Term::number(1.0);
    for _ in 0..200 {
        term = term.neg();
    }
    let simplified = simplify(&term);
    assert!(!simplified.is_zero());
}

#[test]
fn indexing_a_vector_gives_a_scalar_of_its_dimension() {
    let scope = Scope::from_items(&[field("v", "m/s", "Edge")]);
    let indexed = scope
        .translate(&law_expr("law L over Tank { v[0] == 0<m/s> }"))
        .expect("indexing a vector");
    assert_eq!(indexed.form(), Form::Point);
    assert_eq!(indexed.dimension(), dimension("m/s"));
    assert!(check_forms(&indexed).is_empty());
}

#[test]
fn indexing_a_vector_literal_folds_to_its_component() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let indexed = scope
        .translate(&law_expr("law L over Tank { (2, 4, 6)<m/s>[1] == 0<m/s> }"))
        .expect("indexing a vector literal");
    assert_eq!(indexed.form(), Form::Point);
    assert_eq!(indexed.dimension(), dimension("m/s"));
    let folded = simplify(&indexed);
    match folded.kind() {
        TermKind::Constant(quantity) => assert_eq!(quantity.value(), 4.0),
        other => panic!("expected the second component, found {other:?}"),
    }
}

#[test]
fn modulo_of_dimensionless_literals_folds() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let remainder = scope
        .translate(&law_expr("law L over Tank { 5 % 2 == 1 }"))
        .expect("5 % 2");
    assert_eq!(remainder.form(), Form::Point);
    assert_eq!(remainder.dimension(), Dimension::dimensionless());
    match simplify(&remainder).kind() {
        TermKind::Constant(quantity) => assert_eq!(quantity.value(), 1.0),
        other => panic!("expected a folded remainder, found {other:?}"),
    }
}

#[test]
fn modulo_rejects_dimensioned_operands() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    let error = scope
        .translate(&law_expr("law L over Tank { 5<K> % 2 == 0 }"))
        .expect_err("modulo of a dimensioned quantity must fail");
    assert!(error.message.contains("dimensionless"), "{}", error.message);
}

#[test]
fn simplify_does_not_zero_collapse_nonzero_functions_or_invalid_divisions_and_powers() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    for source in [
        "law L over Tank { cos(0) == 0 }",
        "law L over Tank { exp(0) == 0 }",
        "law L over Tank { ln(0) == 0 }",
        "law L over Tank { log(0) == 0 }",
        "law L over Tank { (1<K> / 0) == 0<K> }",
        "law L over Tank { (0 / 0) == 0 }",
        "law L over Tank { 0^(-1) == 0 }",
    ] {
        let term = scope.translate(&law_expr(source)).expect(source);
        assert!(
            !simplify(&term).is_zero(),
            "{source} must not collapse to zero"
        );
    }
    for source in [
        "law L over Tank { sin(0) == 0 }",
        "law L over Tank { tanh(0) == 0 }",
        "law L over Tank { atan(0) == 0 }",
        "law L over Tank { erf(0) == 0 }",
        "law L over Tank { (0<K> / T) == 0 }",
        "law L over Tank { 0^2 == 0 }",
    ] {
        let term = scope.translate(&law_expr(source)).expect(source);
        assert!(simplify(&term).is_zero(), "{source} must collapse to zero");
    }
}

#[test]
fn partial_spatial_derivatives_divide_by_length() {
    let scope = Scope::from_items(&[scalar_field("T", "K")]);
    for var in ["x", "y", "z"] {
        let term = scope
            .translate(&law_expr(&format!(
                "law L over Tank {{ ∂T/∂{var} == 0<K/m> }}"
            )))
            .expect("spatial partial");
        assert_eq!(term.dimension(), dimension("K/m"), "∂T/∂{var}");
    }
    let dt = scope
        .translate(&law_expr("law L over Tank { ∂T/∂t == 0<K/s> }"))
        .expect("time partial");
    assert_eq!(dt.dimension(), dimension("K/s"));
}

#[test]
fn translate_function_preserves_argument_frame() {
    let items = parse(
        r#"
domain Tank : Volume2D<m>
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell over self = 300<K> }
function id_typed(a: Scalar<K>) = a
function id_untyped(a) = a
"#,
    )
    .expect("parse");
    let scope = Scope::from_items(&items);
    let typed = scope
        .translate(&law_expr("law L over Tank { id_typed(Ball.T_s) == 0<K> }"))
        .expect("typed call");
    assert_eq!(typed.frame(), Some(Frame::Lagrangian));
    let untyped = scope
        .translate(&law_expr(
            "law L over Tank { id_untyped(Ball.T_s) == 0<K> }",
        ))
        .expect("untyped call");
    assert_eq!(untyped.frame(), Some(Frame::Lagrangian));
}

#[test]
fn ratio_kinds_are_not_erased_by_dimensionless_checks() {
    let scope = Scope::from_items(&[field("v", "m/s", "Edge")]);
    let angle_one = Term::constant(physis_core::Quantity::new(
        1.0,
        physis_core::parse_unit("rad").unwrap(),
    ));
    assert_eq!(
        simplify(&angle_one.clone().mul(Term::number(2.0)).unwrap()).dimension(),
        *physis_core::parse_unit("rad").unwrap().dimension()
    );
    assert!(
        scope
            .translate(&law_expr("law L over Tank { 1<rad> % 1<rad> == 0 }"))
            .is_err()
    );
    assert!(
        scope
            .translate(&law_expr("law L over Tank { v[0<rad>] == 0<m/s> }"))
            .is_err()
    );
    assert!(
        scope
            .translate(&law_expr("law L over Tank { sin(1<rad>) == 0 }"))
            .is_ok()
    );
    assert!(
        scope
            .translate(&law_expr("law L over Tank { exp(1<rad>) == 0 }"))
            .is_err()
    );
}
