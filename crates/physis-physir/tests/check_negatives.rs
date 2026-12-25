//! The negative corpus: each snippet seeds exactly one mistake and the checker
//! must produce the corresponding typed diagnostic.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, diagnose};
use physis_syntax::parse;

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    let items = parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"));
    diagnose(&items)
}

fn contains(source: &str, predicate: impl Fn(&DiagnosticKind) -> bool) -> bool {
    diagnostics(source)
        .iter()
        .any(|found| predicate(&found.kind))
}

#[test]
fn wrong_unit_on_a_let_is_a_dimension_mismatch() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Bad over Tank {
    let q : Scalar<m> = 2.0<s>
    T == 0<K>
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
    )));
}

#[test]
fn an_unbalanced_reaction_names_the_element() {
    let source = r#"
domain Tissue : Volume3D<m>
reaction Burn over Tissue conserves atoms {
    Glucose -> 6 CO2
}
"#;
    let found = diagnostics(source);
    assert!(found.iter().any(|diagnostic| matches!(
        &diagnostic.kind,
        DiagnosticKind::AtomImbalance { element, .. } if element == "H" || element == "O"
    )));
}

#[test]
fn conserves_energy_without_an_energy_flux_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Fake over Tank conserves energy { ∂T/∂t == 0<K/s> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::ConservationMissing { quantity } if quantity == "energy"
    )));
}

#[test]
fn a_divergence_of_the_wrong_quantity_is_a_conservation_error() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Fake over Tank conserves momentum { ∇ · (∇T) == 0<K/m²> }
"#;
    let found = diagnostics(source);
    let mismatch = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::ConservationFluxMismatch { quantity, .. } if quantity == "momentum"
            )
        })
        .expect("a divergence of the wrong quantity is reported");
    assert!(
        mismatch
            .diagnostic
            .message
            .contains("every divergence carries another quantity"),
        "{}",
        mismatch.diagnostic.message
    );
}

#[test]
fn conserves_energy_with_the_wrong_flux_sign_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Fake(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == -(∇ · (m.k * ∇T))
}
"#;
    let found = diagnostics(source);
    let sign = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::ConservationSign { quantity } if quantity == "energy"
            )
        })
        .expect("the wrong flux sign is reported");
    assert!(
        sign.diagnostic.message.contains("same sign"),
        "{}",
        sign.diagnostic.message
    );
}

#[test]
fn conserves_energy_with_the_same_side_flux_sign_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Fake(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t + ∇ · (m.k * ∇T) == 0<W/m³>
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::ConservationSign { quantity } if quantity == "energy"
    )));
}

#[test]
fn conserves_energy_balanced_only_by_a_source_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
field q : Scalar<W/m³> @Cell over Tank = 1<W/m³>
law Fake(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == q
}
"#;
    let found = diagnostics(source);
    let issue = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::ConservationSource { quantity } if quantity == "energy"
            )
        })
        .expect("a source-only balance is reported");
    assert!(
        issue.diagnostic.message.contains("source"),
        "{}",
        issue.diagnostic.message
    );
}

#[test]
fn a_zero_flux_density_rate_still_checks_clean() {
    let source = r#"
domain Tank : Volume3D<m>
field e : Scalar<J/m³> @Cell over Tank = 1<J/m³>
law Balanced over Tank conserves energy { ∂e/∂t == 0<W/m³> }
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn partial_time_of_a_body_field_is_a_frame_error() {
    let source = r#"
domain Sphere : Volume3D<m>
material Steel { rho: 7850.0<kg/m³> }
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell over self = 600.0<K> }
law BadSolid over Sphere conserves energy { ∂T_s/∂t == 0<K/s> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::FrameViolation { .. }
    )));
}

#[test]
fn divergence_of_a_cell_is_a_topological_error() {
    let source = r#"
domain Tank : Volume3D<m>
field c : Cell<kg/m³> @Cell over Tank = 1.0<kg/m³>
law Bad over Tank { ∇ · c == 0<1/m> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::TopologicalForm { .. }
    )));
}

#[test]
fn mismatched_couple_dimensions_are_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field u : Vector<m/s> @Edge over A
field w : Vector<K> @Edge over B
couple Bad on S = ∂(A ∩ B) { u|_S == w|_S }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::CoupleDimensionMismatch { .. }
    )));
}

#[test]
fn an_undeclared_boundary_variable_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
couple Bad on S = ∂(A ∩ B) { ghost|_S == 0<1> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::UndeclaredBoundaryVariable { name } if name == "ghost"
    )));
}

#[test]
fn an_unknown_material_is_an_undefined_reference() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank
law Bad(m: Unobtainium) over Tank { T == 0<K> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { .. }
    )));
}

#[test]
fn an_unknown_field_is_an_undefined_reference() {
    let source = r#"
domain Tank : Volume3D<m>
law Bad over Tank { mystery == 0<1> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "mystery"
    )));
}

#[test]
fn an_unknown_body_member_is_an_undefined_reference() {
    let source = r#"
domain Tank : Volume3D<m>
law Bad over Tank { Ghost.pos == 0<1> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { .. }
    )));
}

#[test]
fn an_unparseable_field_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<furlong> @Cell over Tank
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::UnitNotParseable { unit } if unit == "furlong"
    )));
}

#[test]
fn a_field_from_the_removed_set_cannot_be_mentioned() {
    let source = r#"
domain Tank : Volume3D<m>
domain Sphere : Volume3D<m>
field T_s : Scalar<K> @Cell over Sphere = 600.0<K>
law Bad over Tank \ Sphere { T_s == 0<K> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::RemovedSetReference { field, domain }
            if field == "T_s" && domain == "Sphere"
    )));
}

#[test]
fn an_unknown_refinement_target_is_an_undefined_reference() {
    let source = r#"
domain Tank : Volume3D<m>
solve S for 1.0<s> { refine Nowhere where 1 < 2 }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "Nowhere"
    )));
}

#[test]
fn a_charge_imbalance_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
species Ion in Tank { formula: "H", charge: 1 }
species Atom in Tank { formula: "H", charge: 0 }
reaction Bad over Tank conserves atoms { Ion -> Atom }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::ChargeImbalance { reactants, products }
            if *reactants == 1 && *products == 0
    )));
}

#[test]
fn a_species_declaration_can_balance_a_reaction() {
    let source = r#"
domain Tank : Volume3D<m>
species Ethanol in Tank { formula: "C2H6O", charge: 0 }
reaction Ferment over Tank conserves atoms {
    Glucose -> 2 Ethanol + 2 CO2
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn an_unknown_species_is_only_a_warning() {
    let source = r#"
domain Tank : Volume3D<m>
reaction Mystery over Tank conserves atoms { Unobtainium -> Glucose }
"#;
    let found = diagnostics(source);
    assert!(
        found
            .iter()
            .any(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::UnknownSpecies { .. }))
    );
    assert!(
        found.iter().all(|diagnostic| {
            diagnostic.diagnostic.severity == physis_physir::Severity::Warning
        })
    );
}
