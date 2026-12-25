//! User-defined functions: body checking, call arity and parameter dimensions.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, diagnose};
use physis_syntax::parse;

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    let items = parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"));
    diagnose(&items)
}

fn dimension_details(found: &[CheckDiagnostic]) -> Vec<&str> {
    found
        .iter()
        .filter_map(|diagnostic| match &diagnostic.kind {
            DiagnosticKind::Dimensional { detail } => Some(detail.as_str()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_law_can_call_a_user_defined_function() {
    let source = r#"
domain Tank : Volume3D<m>
function speed(d: Scalar<m>, t: Scalar<s>) = d / t
law Flow over Tank {
    speed(2<m>, 4<s>) == 0.5<m/s>
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn an_unannotated_parameter_is_inferred_from_its_argument() {
    let source = r#"
domain Tank : Volume3D<m>
function double(x) = 2 * x
law Doubled over Tank {
    double(3<m>) == 6<m>
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn an_unannotated_parameter_is_inferred_from_an_additive_body() {
    let source = r#"
domain Tank : Volume3D<m>
function offset(x) = x + 1<m>
law Offset over Tank {
    offset(2<m>) == 3<m>
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn calling_a_function_with_the_wrong_arity_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
function speed(d: Scalar<m>, t: Scalar<s>) = d / t
law Flow over Tank {
    speed(2<m>) == 0.5<m/s>
}
"#;
    let found = diagnostics(source);
    assert!(
        dimension_details(&found)
            .iter()
            .any(|detail| detail.contains("takes 2 argument(s), found 1")),
        "{found:#?}"
    );
}

#[test]
fn calling_a_function_with_the_wrong_parameter_dimension_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
function speed(d: Scalar<m>, t: Scalar<s>) = d / t
law Flow over Tank {
    speed(2<s>, 4<s>) == 0.5<m/s>
}
"#;
    let found = diagnostics(source);
    assert!(
        dimension_details(&found)
            .iter()
            .any(|detail| detail.contains("parameter `d` expects")),
        "{found:#?}"
    );
}

#[test]
fn a_dimensionally_unbalanced_function_body_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
function bad(x: Scalar<m>) = x + 1<s>
"#;
    let found = diagnostics(source);
    assert!(
        found
            .iter()
            .any(|diagnostic| diagnostic.declaration == "bad"
                && matches!(diagnostic.kind, DiagnosticKind::Dimensional { .. })),
        "{found:#?}"
    );
}

#[test]
fn an_inferred_parameter_still_checks_the_body_at_the_call_site() {
    let source = r#"
domain Tank : Volume3D<m>
function offset(x) = x + 1<m>
law Offset over Tank {
    offset(2<s>) == 3<m>
}
"#;
    let found = diagnostics(source);
    assert!(
        dimension_details(&found)
            .iter()
            .any(|detail| detail.contains("dimension")),
        "{found:#?}"
    );
}

#[test]
fn a_recursive_function_is_reported_instead_of_looping() {
    let source = r#"
domain Tank : Volume3D<m>
function loop(x: Scalar<1>) = loop(x)
"#;
    let found = diagnostics(source);
    assert!(
        dimension_details(&found)
            .iter()
            .any(|detail| detail.contains("recursive call")),
        "{found:#?}"
    );
}
