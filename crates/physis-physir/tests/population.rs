//! Checker acceptance tests for `population` declarations.

use physis_physir::check::{DiagnosticKind, check, diagnose};
use physis_syntax::parse;

const VALID: &str = r#"
domain Dish : Volume3D<mm> [box: (0..1, 0..1, 0..1)]
species Bacterium in Dish
population Colony : Agents<Bacterium> over Dish {
    species: Bacterium
    count: 100
    birth: 0.5<1/s>
    death: 0.1<1/s>
}
"#;

fn items(source: &str) -> Vec<physis_syntax::Item> {
    parse(source).unwrap_or_else(|errors| panic!("source must parse: {errors:#?}"))
}

#[test]
fn a_valid_population_checks_clean() {
    assert_eq!(check(&items(VALID)), Vec::new());
    assert_eq!(diagnose(&items(VALID)), Vec::new());
}

#[test]
fn an_undeclared_species_is_rejected() {
    let source = VALID.replace("species: Bacterium", "species: Unobtainium");
    let diagnostics = diagnose(&items(&source));
    assert!(
        diagnostics.iter().any(|found| matches!(
            &found.kind,
            DiagnosticKind::PopulationSpecies { name: Some(name) } if name == "Unobtainium"
        )),
        "expected an undeclared-species diagnostic, got {diagnostics:#?}"
    );
}

#[test]
fn a_non_positive_rate_is_rejected() {
    let source = VALID.replace("death: 0.1<1/s>", "death: 0.0<1/s>");
    let diagnostics = diagnose(&items(&source));
    assert!(
        diagnostics.iter().any(|found| matches!(
            &found.kind,
            DiagnosticKind::PopulationProperty { property, .. } if property == "death"
        )),
        "expected a death-rate diagnostic, got {diagnostics:#?}"
    );
}

#[test]
fn a_rate_without_a_rate_unit_is_rejected() {
    let source = VALID.replace("birth: 0.5<1/s>", "birth: 0.5<m>");
    let diagnostics = diagnose(&items(&source));
    assert!(
        diagnostics.iter().any(|found| matches!(
            &found.kind,
            DiagnosticKind::PopulationProperty { property, .. } if property == "birth"
        )),
        "expected a birth-rate diagnostic, got {diagnostics:#?}"
    );
}

#[test]
fn a_zero_or_missing_count_is_rejected() {
    let zero = VALID.replace("count: 100", "count: 0");
    assert!(
        diagnose(&items(&zero)).iter().any(|found| matches!(
            &found.kind,
            DiagnosticKind::PopulationProperty { property, .. } if property == "count"
        )),
        "zero count must be rejected"
    );
    let missing = VALID.replace("    count: 100\n", "");
    assert!(
        diagnose(&items(&missing)).iter().any(|found| matches!(
            &found.kind,
            DiagnosticKind::PopulationProperty { property, .. } if property == "count"
        )),
        "a missing count must be rejected"
    );
}

#[test]
fn an_unknown_domain_is_rejected() {
    let source = VALID.replace("over Dish", "over Nowhere");
    let diagnostics = diagnose(&items(&source));
    assert!(
        diagnostics.iter().any(|found| matches!(
            &found.kind,
            DiagnosticKind::UndefinedReference { name } if name == "Nowhere"
        )),
        "expected an unknown-domain diagnostic, got {diagnostics:#?}"
    );
}
