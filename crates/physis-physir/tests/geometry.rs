//! 3D geometry: domain boxes and body shapes.
//!
//! The positive cases pin the three reference programs (2D unchanged, the new
//! 3D one clean); the negative corpus seeds one geometry mistake per snippet
//! and requires its typed diagnostic.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, check, diagnose};
use physis_syntax::parse;

const HOT_SPHERE_2D: &str = include_str!("../../../examples/hot_sphere_2d.phys");
const HOT_SPHERE_3D: &str = include_str!("../../../examples/hot_sphere_3d.phys");
const TISSUE_OXYGEN_2D: &str = include_str!("../../../examples/tissue_oxygen_2d.phys");
const CAPILLARY_O2: &str = include_str!("../../../examples/capillary_o2.phys");

fn items(source: &str) -> Vec<physis_syntax::Item> {
    parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"))
}

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    diagnose(&items(source))
}

fn contains(source: &str, predicate: impl Fn(&DiagnosticKind) -> bool) -> bool {
    diagnostics(source)
        .iter()
        .any(|found| predicate(&found.kind))
}

#[test]
fn the_3d_example_checks_clean() {
    let items = items(HOT_SPHERE_3D);
    assert_eq!(items.len(), 12);
    assert_eq!(check(&items), Vec::new());
    assert_eq!(diagnose(&items), Vec::new());
}

#[test]
fn the_2d_examples_keep_their_item_counts_and_diagnostics() {
    for (source, expected) in [
        (HOT_SPHERE_2D, 12),
        (TISSUE_OXYGEN_2D, 9),
        (CAPILLARY_O2, 8),
    ] {
        let items = items(source);
        assert_eq!(items.len(), expected);
        assert_eq!(diagnose(&items), Vec::new());
    }
}

#[test]
fn a_2d_box_on_a_3d_domain_names_the_arity_gap() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0..2, 0..2)]
"#;
    let found = diagnostics(source);
    let diagnostic = found
        .iter()
        .find(|found| matches!(found.kind, DiagnosticKind::DomainBoxArity { .. }))
        .expect("a 2-component box on a 3D domain is an error");
    assert!(matches!(
        diagnostic.kind,
        DiagnosticKind::DomainBoxArity {
            expected: 3,
            found: 2,
            ..
        }
    ));
    let message = &diagnostic.diagnostic.message;
    assert!(message.contains("3D"), "{message}");
    assert!(message.contains("2 component"), "{message}");
    assert!(message.contains("needs 3"), "{message}");
}

#[test]
fn a_3d_box_on_a_2d_domain_names_the_arity_gap() {
    let source = r#"
domain Tank : Volume2D<m> [box: (0..2, 0..2, 0..2)]
"#;
    let found = diagnostics(source);
    let diagnostic = found
        .iter()
        .find(|found| matches!(found.kind, DiagnosticKind::DomainBoxArity { .. }))
        .expect("a 3-component box on a 2D domain is an error");
    assert!(matches!(
        diagnostic.kind,
        DiagnosticKind::DomainBoxArity {
            expected: 2,
            found: 3,
            ..
        }
    ));
    let message = &diagnostic.diagnostic.message;
    assert!(message.contains("2D"), "{message}");
    assert!(message.contains("3 component"), "{message}");
    assert!(message.contains("needs 2"), "{message}");
}

#[test]
fn a_sphere_that_pokes_out_of_the_box_is_an_error() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0..2, 0..2, 0..2)]
body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 5<cm>), pos: (1.98, 1.0, 1.0)<m>
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::BodyOutsideDomain { body, domain }
                if body == "Sphere" && domain == "Tank"
        )),
        "{found:#?}"
    );
}

#[test]
fn a_sphere_inside_the_box_is_accepted() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0..2, 0..2, 0..2)]
body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 5<cm>), pos: (1.0, 1.0, 1.8)<m>
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn a_shape_without_a_radius_is_an_error() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0..2, 0..2, 0..2)]
body Sphere : RigidBody<Steel> {
    shape: Sphere3D(), pos: (1.0, 1.0, 1.0)<m>
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::MissingShapeArgument { body, shape, argument }
                if body == "Sphere" && shape == "Sphere3D" && argument == "radius"
        )),
        "{found:#?}"
    );
}

#[test]
fn an_unknown_geometry_type_name_is_an_error() {
    let source = r#"
domain Tank : Volume4D<m> [box: (0..2, 0..2, 0..2, 0..2)]
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::UnknownGeometryType { name } if name == "Volume4D"
        )),
        "{found:#?}"
    );
}

#[test]
fn a_box_with_mismatched_units_is_a_dimension_mismatch() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0<m>..2<m>, 0<s>..2<s>, 0<m>..2<m>)]
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
    )));
}

#[test]
fn a_box_unit_that_disagrees_with_the_domain_coordinate_is_a_dimension_mismatch() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0<s>..2<s>, 0<s>..2<s>, 0<s>..2<s>)]
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
    )));
}
