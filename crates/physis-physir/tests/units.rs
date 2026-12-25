//! Unit validation in the positions the dimensional checker does not type:
//! domain type arguments, attributes, bindings, initialisers and settings.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, check, diagnose};
use physis_syntax::parse;

fn items(source: &str) -> Vec<physis_syntax::Item> {
    parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"))
}

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    diagnose(&items(source))
}

fn unparseable_unit(source: &str, unit: &str) -> Option<CheckDiagnostic> {
    diagnostics(source)
        .into_iter()
        .find(|found| matches!(&found.kind, DiagnosticKind::UnitNotParseable { unit: found } if found == unit))
}

#[test]
fn an_unparseable_domain_coordinate_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<furlong>
"#;
    let found = unparseable_unit(source, "furlong").expect("furlong is not a unit");
    assert_eq!(found.declaration, "Tank");
    assert!(
        found.diagnostic.message.contains("coordinate unit"),
        "{}",
        found.diagnostic.message
    );
}

#[test]
fn an_unparseable_attribute_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m> [adaptive: 2furlong..5cm]
"#;
    let found = unparseable_unit(source, "furlong").expect("furlong is not a unit");
    assert_eq!(found.declaration, "Tank");
    assert!(
        found.diagnostic.message.contains("attribute `adaptive`"),
        "{}",
        found.diagnostic.message
    );
}

#[test]
fn an_unparseable_box_unit_names_the_attribute() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0furlong..2, 0..2, 0..2)]
"#;
    let found = unparseable_unit(source, "furlong").expect("furlong is not a unit");
    assert_eq!(found.declaration, "Tank");
    assert!(
        found.diagnostic.message.contains("box"),
        "{}",
        found.diagnostic.message
    );
    assert_eq!(
        diagnostics(source)
            .iter()
            .filter(|found| matches!(found.kind, DiagnosticKind::UnitNotParseable { .. }))
            .count(),
        1,
        "the same bad unit should be reported once"
    );
}

#[test]
fn bad_units_in_different_positions_are_both_reported() {
    let source = r#"
domain Tank : Volume3D<furlong> [adaptive: 2furlong..5cm]
"#;
    let messages: Vec<String> = diagnostics(source)
        .into_iter()
        .filter(|found| matches!(found.kind, DiagnosticKind::UnitNotParseable { .. }))
        .map(|found| found.diagnostic.message)
        .collect();
    assert_eq!(messages.len(), 2, "{messages:#?}");
    assert!(
        messages
            .iter()
            .any(|message| message.contains("coordinate unit")),
        "{messages:#?}"
    );
    assert!(
        messages
            .iter()
            .any(|message| message.contains("attribute `adaptive`")),
        "{messages:#?}"
    );
}

#[test]
fn an_unparseable_binding_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<slug/ft³> }
species O2 in Tank { formula: O2, D: 2.0e-9<furlong²/s> }
"#;
    let material = unparseable_unit(source, "slug/ft³").expect("slug is not a unit");
    assert_eq!(material.declaration, "Water");
    assert!(
        material.diagnostic.message.contains("entry `rho0`"),
        "{}",
        material.diagnostic.message
    );
    let species = unparseable_unit(source, "furlong²/s").expect("furlong is not a unit");
    assert_eq!(species.declaration, "O2");
    assert!(
        species.diagnostic.message.contains("entry `D`"),
        "{}",
        species.diagnostic.message
    );
}

#[test]
fn an_unparseable_field_initialiser_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<furlong>
"#;
    let found = unparseable_unit(source, "furlong").expect("furlong is not a unit");
    assert_eq!(found.declaration, "T");
    assert!(
        found.diagnostic.message.contains("initial value"),
        "{}",
        found.diagnostic.message
    );
}

#[test]
fn an_unparseable_body_property_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0..2, 0..2, 0..2)]
body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 5<cm>), pos: (1.0, 1.0, 1.0)<m>,
    vel: (0, 0, 0)<furlong/s>
}
"#;
    let found = unparseable_unit(source, "furlong/s").expect("furlong is not a unit");
    assert_eq!(found.declaration, "Sphere");
    assert!(
        found.diagnostic.message.contains("property `vel`"),
        "{}",
        found.diagnostic.message
    );
}

#[test]
fn an_unparseable_reaction_and_solve_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
species O2 in Tank { formula: O2 }
reaction R over Tank {
    Glucose + 6 O2 -> 6 CO2 + 6 H2O
    rate : michaelis_menten(Vmax: 1.2<furlong/(m³*s)>, Km: 0.015<mol/m³>, substrate: O2)
}
solve S for 1.0<furlong> { }
"#;
    let reaction = unparseable_unit(source, "furlong/(m³*s)").expect("furlong is not a unit");
    assert_eq!(reaction.declaration, "R");
    assert!(
        reaction.diagnostic.message.contains("entry `rate`"),
        "{}",
        reaction.diagnostic.message
    );
    let solve = unparseable_unit(source, "furlong").expect("furlong is not a unit");
    assert_eq!(solve.declaration, "S");
    assert!(
        solve.diagnostic.message.contains("horizon"),
        "{}",
        solve.diagnostic.message
    );
}

#[test]
fn an_unparseable_couple_annotation_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
domain Vessel : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
field Q : Scalar<K> @Cell over Vessel = 293.15<K>
couple C on S = ∂(Tank ∩ Vessel) {
    let scale : Scalar<furlong> = 1.0<K>
    T|_S == Q|_S
}
"#;
    let found = unparseable_unit(source, "furlong").expect("furlong is not a unit");
    assert_eq!(found.declaration, "C");
    assert!(
        found
            .diagnostic
            .message
            .contains("annotation of `let scale`"),
        "{}",
        found.diagnostic.message
    );
}

#[test]
fn valid_units_in_untyped_positions_check_clean() {
    let source = r#"
domain Tank : Volume3D<mm> [box: (0..1, 0..1, 0..1), adaptive: 5um..40um]
material Water { rho0: 998.0<kg/m³>, mu: 1.0e-3<Pa*s> }
species O2 in Tank { formula: O2, D: 2.0e-9<m²/s> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
population Colony : Agents<O2> over Tank {
    species: O2
    count: 10
    birth: 0.5<1/s>
}
reaction R over Tank {
    Glucose + 6 O2 -> 6 CO2 + 6 H2O
    rate : michaelis_menten(Vmax: 1.2<mol/(m³*s)>, Km: 0.015<mol/m³>, substrate: O2)
}
solve S for 1.0<s> {
    refine Tank where |T| > 1<K>
    timestep : local_cfl(max_courant: 0.5)
}
"#;
    assert_eq!(check(&items(source)), Vec::new());
    assert_eq!(diagnose(&items(source)), Vec::new());
}

#[test]
fn valid_body_units_check_clean() {
    let source = r#"
domain Tank : Volume3D<m> [box: (0..2, 0..2, 0..2)]
body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 5<cm>), pos: (1.0, 1.0, 1.0)<m>,
    vel: (0, 0, 0)<m/s>, omega: 0<rad/s>
}
"#;
    assert_eq!(diagnose(&items(source)), Vec::new());
}
