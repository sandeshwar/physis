//! Acceptance tests for the PhysIR checker: the reference programs check
//! clean, diagnostics are declared in source order, and malformed prefixes
//! never panic.

use physis_physir::check::{check, diagnose};
use physis_syntax::parse;

const HOT_SPHERE: &str = include_str!("../../../examples/hot_sphere_2d.phys");
const CAPILLARY: &str = include_str!("../../../examples/capillary_o2.phys");

fn items(source: &str) -> Vec<physis_syntax::Item> {
    parse(source).unwrap_or_else(|errors| panic!("source must parse: {errors:#?}"))
}

#[test]
fn the_hot_sphere_example_checks_clean() {
    assert_eq!(check(&items(HOT_SPHERE)), Vec::new());
    assert_eq!(diagnose(&items(HOT_SPHERE)), Vec::new());
}

#[test]
fn the_capillary_example_checks_clean() {
    assert_eq!(check(&items(CAPILLARY)), Vec::new());
    assert_eq!(diagnose(&items(CAPILLARY)), Vec::new());
}

#[test]
fn an_angle_equation_checks_clean() {
    let source = r#"
domain Tank : Volume3D<m>
law Turn over Tank { 1<rad> == 1<sr> }
"#;
    assert_eq!(check(&items(source)), Vec::new());
}

#[test]
fn a_couple_bounding_the_coupled_domains_checks_clean() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field u : Scalar<K> @Cell over A
field w : Scalar<K> @Cell over B
couple Good on S = ∂(A ∩ B) { u|_S == w|_S }
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn string_labels_and_interpolations_check_clean() {
    let source = r#"
domain Tank : Volume2D<m> [box: (0..1, 0..1)]
material Water {
    title: "Water at {T_ref}",
    rho0: 998.0<kg/m³>,
    cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>
}
field T : Scalar<K> @Cell over Tank = 293.15<K>
body Ball : RigidBody<Water> {
    shape: Circle2D(radius: 5<cm>),
    pos: (0.5, 0.5)<m>,
    fluid: "Water",
    load_axis: "y",
    label: "Ball at {T}"
}
species O2 in Tank { formula: "O2", label: "oxygen" }
population Colony : Agents<O2> over Tank {
    species: "O2",
    count: 100,
    birth: 0.5<1/s>,
    title: "colony-{T}"
}
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn raw_string_labels_check_clean() {
    let source = r##"
domain Tank : Volume3D<m>
species H2O in Tank {
    formula: r"H2O",
    label: r#"water "sample" \{T\}"#
}
"##;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn implicit_multiplication_checks_clean() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank
law Scaled over Tank { 2(3<m>) == 6<m>, 2(T) == 2 * T }
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn every_example_program_checks_clean() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut paths: Vec<_> = std::fs::read_dir(&directory)
        .expect("examples directory")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "phys")
        })
        .collect();
    paths.sort();
    assert!(
        !paths.is_empty(),
        "no examples found in {}",
        directory.display()
    );
    for path in paths {
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        let items = parse(&source)
            .unwrap_or_else(|errors| panic!("{}: parse failed: {errors:#?}", path.display()));
        let found = diagnose(&items);
        assert!(
            found.is_empty(),
            "{}: the checker reported {found:#?}",
            path.display()
        );
    }
}

#[test]
fn every_prefix_of_the_examples_is_safe() {
    for source in [HOT_SPHERE, CAPILLARY] {
        for (end, ch) in source.char_indices() {
            let boundary = end + ch.len_utf8();
            let prefix = source.get(..boundary).unwrap_or_default();
            if let Ok(items) = parse(prefix) {
                let _ = check(&items);
                let _ = diagnose(&items);
            }
        }
    }
}

#[test]
fn diagnostics_are_ordered_by_declaration() {
    let source = r#"
domain Tank : Volume3D<m>
field First : Scalar<furlong> @Cell over Tank
field Second : Scalar<cubit> @Cell over Tank
law Third over Tank { mystery == 0<1> }
"#;
    let diagnostics = diagnose(&items(source));
    let declarations: Vec<&str> = diagnostics
        .iter()
        .map(|found| found.declaration.as_str())
        .collect();
    assert_eq!(declarations, vec!["First", "Second", "Third"]);
}

#[test]
fn diagnostics_name_their_declaration() {
    let source = r#"
domain Tank : Volume3D<m>
law Broken over Tank { 1<m> == 1<s> }
"#;
    let diagnostics = check(&items(source));
    assert_eq!(diagnostics.len(), 1);
    assert!(
        diagnostics[0].message.contains("Broken"),
        "{}",
        diagnostics[0].message
    );
}

#[test]
fn consistent_type_and_marker_combinations_check_clean() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank
field p : Scalar<Pa> @Point over Tank
field q : Scalar<Pa> @Vertex over Tank
field r : Scalar<Pa> @Node over Tank
field v : Vector<m/s> @Edge over Tank
field heat : Flux<W/(m*K)> @Face over Tank
field rho : Cell<kg/m³> @Cell over Tank
field unknown : Mystery @Face over Tank
field arbitrary : Scalar<K> @Hinge over Tank
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn exterior_identities_check_clean_against_zero() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank
field v : Vector<m/s> @Edge over Tank
law DivCurl over Tank { ∇ · (∇ × v) == 0 }
law CurlGrad over Tank { ∇ × (∇T) == 0 }
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn exterior_identities_also_match_a_dimensioned_zero() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank
field v : Vector<m/s> @Edge over Tank
law DivCurl over Tank { ∇ · (∇ × v) == 0<1/(m*s)> }
law CurlGrad over Tank { ∇ × (∇T) == 0<K/(m*m)> }
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn vector_indexing_checks_clean() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank
field v : Vector<m/s> @Edge over Tank
law Indexed over Tank {
    let vx : Scalar<m/s> = v[0]
    vx == 0<m/s>
}
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn indexing_rejects_a_dimensioned_index() {
    let source = r#"
domain Tank : Volume3D<m>
field v : Vector<m/s> @Edge over Tank
law Bad over Tank { v[1<m>] == 0<m/s> }
"#;
    let diagnostics = diagnose(&items(source));
    assert_eq!(diagnostics.len(), 1, "{diagnostics:#?}");
    assert!(
        diagnostics[0].diagnostic.message.contains("dimensionless"),
        "{}",
        diagnostics[0].diagnostic.message
    );
}

#[test]
fn indexing_rejects_a_non_integer_index() {
    let source = r#"
domain Tank : Volume3D<m>
field v : Vector<m/s> @Edge over Tank
law Bad over Tank { v[0.5] == 0<m/s> }
"#;
    let diagnostics = diagnose(&items(source));
    assert_eq!(diagnostics.len(), 1, "{diagnostics:#?}");
    assert!(
        diagnostics[0].diagnostic.message.contains("integer"),
        "{}",
        diagnostics[0].diagnostic.message
    );
}

#[test]
fn indexing_rejects_a_scalar() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank
law Bad over Tank { T[0] == 0<K> }
"#;
    let diagnostics = diagnose(&items(source));
    assert_eq!(diagnostics.len(), 1, "{diagnostics:#?}");
    assert!(
        diagnostics[0].diagnostic.message.contains("scalar"),
        "{}",
        diagnostics[0].diagnostic.message
    );
}

#[test]
fn modulo_of_dimensionless_operands_checks_clean() {
    let source = r#"
domain Tank : Volume3D<m>
law Mod over Tank { (5 % 2) == 1 }
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn modulo_rejects_dimensioned_operands() {
    let source = r#"
domain Tank : Volume3D<m>
law Mod over Tank { (5<m> % 2) == 0 }
"#;
    let diagnostics = diagnose(&items(source));
    assert_eq!(diagnostics.len(), 1, "{diagnostics:#?}");
    assert!(
        diagnostics[0].diagnostic.message.contains("dimensionless"),
        "{}",
        diagnostics[0].diagnostic.message
    );
}
