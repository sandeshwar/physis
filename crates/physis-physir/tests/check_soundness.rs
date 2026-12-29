//! Soundness regressions for conservation, stoichiometry and material checks.
//!
//! Each test closes an escape hatch verified in review P6/P7: a negative test
//! seeds the invalid module and expects the typed diagnostic.

use physis_physir::Severity;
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

fn assert_clean(source: &str) {
    let found = diagnostics(source);
    assert!(found.is_empty(), "expected a clean check, got {found:#?}");
}

#[test]
fn material_bindings_must_be_physically_admissible() {
    for (binding, value) in [
        ("rho", "-1.0<kg/m³>"),
        ("rho", "0.0<kg/m³>"),
        ("rho0", "-998.0<kg/m³>"),
        ("cp", "0.0<J/(kg*K)>"),
        ("k", "-0.6<W/(m*K)>"),
        ("mu", "-1.0e-3<Pa*s>"),
        ("T_ref", "0.0<K>"),
        ("T_ref", "-10.0<K>"),
        ("E", "-200.0<GPa>"),
        ("nu", "0.5"),
        ("nu", "-1.0"),
        ("D", "-1.0e-9<m²/s>"),
    ] {
        let source = format!("material Test {{ {binding}: {value} }}\n");
        let found = diagnostics(&source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::MaterialProperty { binding: reported, .. } if reported == binding
            )),
            "{binding}: {value} must be rejected: {found:#?}"
        );
    }
}

#[test]
fn phase_material_bindings_must_be_physically_admissible() {
    let source = r#"
material Test {
    rho: 998.0<kg/m³>,
    phase Solid { rho: -1.0<kg/m³> }
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::MaterialProperty { binding, .. } if binding == "rho"
    )));
}

#[test]
fn material_admissibility_accepts_boundary_values() {
    assert_clean(
        r#"
material Test {
    rho: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.0<W/(m*K)>,
    mu: 0.0<Pa*s>, T_ref: 293.15<K>, E: 200.0<GPa>, poisson: 0.0,
    D: 0.0<m²/s>
}
"#,
    );
}

#[test]
fn constitutive_expressions_are_typed_with_t_and_declared_fields() {
    let temperature = r#"
material Water {
    rho0: 998.0<kg/m³>,
    beta: 2.1e-4<1/K>,
    T_ref: 293.15<K>,
    rho: 998.0<kg/m³>,
    constitutive rho = rho0 * beta * T * T
}
"#;
    let found = diagnostics(temperature);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::ConstitutiveDimension { target, .. } if target == "rho"
        )),
        "{found:#?}"
    );

    let declared_field = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 300<K>
field p : Scalar<Pa> @Cell over Tank = 1<Pa>
material Water {
    rho0: 998.0<kg/m³>,
    rho: 998.0<kg/m³>,
    constitutive rho = p * rho0 / rho0
}
"#;
    assert!(contains(declared_field, |kind| matches!(
        kind,
        DiagnosticKind::ConstitutiveDimension { target, .. } if target == "rho"
    )));

    let valid = r#"
material Water {
    rho0: 998.0<kg/m³>,
    beta: 2.1e-4<1/K>,
    T_ref: 293.15<K>,
    rho: 998.0<kg/m³>,
    constitutive rho = rho0 * (1.0 - beta * (T - T_ref))
}
"#;
    assert_clean(valid);

    let negative = r#"
material Water {
    rho: 998.0<kg/m³>,
    constitutive rho = -1.0<kg/m³>
}
"#;
    assert!(contains(negative, |kind| matches!(
        kind,
        DiagnosticKind::MaterialProperty { binding, .. } if binding == "rho"
    )));
}

#[test]
fn flux_couples_allow_optional_permeability_but_require_other_names() {
    // `permeability` is the documented optional wall parameter: omitting its
    // declaration denotes the fixed-concentration (p -> infinity) limit. Other
    // free identifiers must still be declared.
    let omitted_permeability = r#"
domain Vessel : Volume3D<m>
domain Tissue : Volume3D<m>
field O2_blood : Scalar<mol/m³> @Cell over Vessel = 0.01<mol/m³>
field O2_tissue : Scalar<mol/m³> @Cell over Tissue = 0.0<mol/m³>
couple Wall on M = ∂(Vessel ∩ Tissue) {
    flux(O2_tissue)|_M == permeability * (O2_blood|_M - O2_tissue|_M)
}
"#;
    assert_eq!(diagnostics(omitted_permeability), Vec::new());

    let typo = omitted_permeability.replace("permeability *", "permeabilty *");
    assert!(contains(&typo, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "permeabilty"
    )));

    let missing_flux_field = r#"
domain Vessel : Volume3D<m>
domain Tissue : Volume3D<m>
field O2_blood : Scalar<mol/m³> @Cell over Vessel = 0.01<mol/m³>
field O2_tissue : Scalar<mol/m³> @Cell over Tissue = 0.0<mol/m³>
couple Wall on M = ∂(Vessel ∩ Tissue) {
    let permeability : Scalar<m/s> = 5.0e-3<m/s>
    flux(O2)|_M == permeability * (O2_blood|_M - O2_tissue|_M)
}
"#;
    assert!(contains(missing_flux_field, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "O2"
    )));

    let valid = r#"
domain Vessel : Volume3D<m>
domain Tissue : Volume3D<m>
field O2_blood : Scalar<mol/m³> @Cell over Vessel = 0.01<mol/m³>
field O2_tissue : Scalar<mol/m³> @Cell over Tissue = 0.0<mol/m³>
couple Wall on M = ∂(Vessel ∩ Tissue) {
    let permeability : Scalar<m/s> = 5.0e-3<m/s>
    flux(O2_tissue)|_M == permeability * (O2_blood|_M - O2_tissue|_M)
}
"#;
    assert_clean(valid);
}

const REACTION_SPECIES: &str = r#"
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
"#;

#[test]
fn mass_action_requires_exactly_one_rate_constant() {
    for rate in [
        "mass_action(k: 1.0<1/s>, k: 2.0<1/s>)",
        "mass_action(k: 1.0<1/s>, rate: 2.0<1/s>)",
        "mass_action(k: 1.0<1/s>, extra: 2.0<1/s>)",
        "mass_action()",
    ] {
        let source = format!(
            "{REACTION_SPECIES}reaction R over Tissue conserves atoms {{ A -> B rate: {rate} }}\n"
        );
        let found = diagnostics(&source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::RateLaw { detail } if detail.contains("mass_action")
            )),
            "{rate} must be rejected: {found:#?}"
        );
    }
}

#[test]
fn nonpositive_rate_law_arguments_are_rejected() {
    for rate in [
        "mass_action(k: 0.0<1/s>)",
        "mass_action(k: -1.0<1/s>)",
        "michaelis_menten(Vmax: 0.0<mol/(m³*s)>, Km: 0.1<mol/m³>, substrate: A)",
        "michaelis_menten(Vmax: 1.0<mol/(m³*s)>, Km: -0.1<mol/m³>, substrate: A)",
    ] {
        let source = format!(
            "{REACTION_SPECIES}reaction R over Tissue conserves atoms {{ A -> B rate: {rate} }}\n"
        );
        let found = diagnostics(&source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::RateLaw { detail } if detail.contains("positive")
            )),
            "{rate} must be rejected: {found:#?}"
        );
    }
}

#[test]
fn zero_and_non_integer_stoichiometric_coefficients_are_rejected() {
    for coefficient in ["0", "0.5"] {
        let source = format!(
            "{REACTION_SPECIES}reaction R over Tissue conserves atoms {{ {coefficient} A -> B }}\n"
        );
        let found = diagnostics(&source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::BadCoefficient { .. }
            )),
            "coefficient {coefficient} must be rejected: {found:#?}"
        );
    }
}

#[test]
fn the_rate_law_binding_alias_is_rejected() {
    let source = r#"
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
reaction R over Tissue conserves atoms {
    A -> B
    rate_law: mass_action(k: 0.5<1/s>)
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::RateLaw { detail } if detail.contains("rate_law")
    )));
}

#[test]
fn an_unverifiable_mass_claim_is_reported() {
    let source = r#"
domain Tissue : Volume3D<m>
species Mystery in Tissue { formula: Xx }
reaction R over Tissue conserves mass { Mystery -> Mystery }
"#;
    let found = diagnostics(source);
    let issue = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::UnverifiableBalance { quantity, .. } if quantity == "mass"
            )
        })
        .unwrap_or_else(|| panic!("expected an unverifiable mass balance, got {found:#?}"));
    assert_eq!(issue.diagnostic.severity, Severity::Error);
}

#[test]
fn a_source_on_the_divergence_side_is_rejected() {
    let source = r#"
domain Tank : Volume3D<m>
field e : Scalar<J/m³> @Cell over Tank = 1<J/m³>
field J : Flux<W/m²> @Face over Tank = 1<W/m²>
field q : Scalar<W/m³> @Cell over Tank = 1<W/m³>
law Fake over Tank conserves energy { ∇ · J == q }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::ConservationSource { quantity } if quantity == "energy"
    )));
}

#[test]
fn negative_species_diffusivity_is_rejected() {
    let source = r#"
domain Tissue : Volume3D<m>
species O2 in Tissue { formula: O2, D: -2.0e-9<m²/s> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::SpeciesProperty { binding, .. } if binding == "D"
    )));
}

#[test]
fn unknowns_are_errors_with_claims_and_warnings_without() {
    let claimed = r#"
domain Tissue : Volume3D<m>
reaction R over Tissue conserves atoms { Unobtainium -> Glucose }
"#;
    let found = diagnostics(claimed);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::UnknownSpecies { name } if name == "Unobtainium"
        ) && diagnostic.diagnostic.severity == Severity::Error),
        "{found:#?}"
    );

    let unclaimed = r#"
domain Tissue : Volume3D<m>
reaction R over Tissue { Unobtainium -> Glucose }
"#;
    let found = diagnostics(unclaimed);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::UnknownSpecies { .. }
        ) && diagnostic.diagnostic.severity == Severity::Warning),
        "{found:#?}"
    );
}

#[test]
fn lumped_atp_reactions_are_rejected_and_hydrolysis_balances() {
    let lumped = r#"
domain Tissue : Volume3D<m>
reaction Respire over Tissue conserves atoms, charge {
    Glucose + 6 O2 -> 6 CO2 + 6 H2O + 32 ATP
}
"#;
    assert!(contains(lumped, |kind| matches!(
        kind,
        DiagnosticKind::AtomImbalance { element, .. } if element == "C" || element == "H" || element == "P"
    )));

    let hydrolysis = r#"
domain Tissue : Volume3D<m>
reaction Hydrolysis over Tissue conserves atoms, mass, charge {
    ATP + H2O -> ADP + Pi + H
}
"#;
    assert_clean(hydrolysis);
}

#[test]
fn species_charge_expressions_are_evaluated_and_must_be_integers() {
    for charge in ["1", "1.0", "1<1>", "2 - 1", "-2 + 3"] {
        let source = format!(
            "domain Tissue : Volume3D<m>\nspecies Ion in Tissue {{ formula: H, charge: {charge} }}\nspecies Atom in Tissue {{ formula: H, charge: 0 }}\nreaction R over Tissue conserves charge {{ Ion -> Atom }}\n"
        );
        assert!(
            contains(&source, |kind| matches!(
                kind,
                DiagnosticKind::ChargeImbalance { reactants, products } if *reactants == 1 && *products == 0
            )),
            "charge {charge} should evaluate to 1"
        );
    }
    for charge in ["1.5", "1/2", "1<m>"] {
        let source = format!(
            "domain Tissue : Volume3D<m>\nspecies Ion in Tissue {{ formula: H, charge: {charge} }}\n"
        );
        let found = diagnostics(&source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::SpeciesProperty { binding, .. } if binding == "charge"
            ) || matches!(
                &diagnostic.kind,
                DiagnosticKind::BindingDimension { binding, .. } if binding == "charge"
            )),
            "charge {charge} must be rejected: {found:#?}"
        );
    }
}

#[test]
fn the_species_atoms_binding_is_rejected() {
    let source = r#"
domain Tissue : Volume3D<m>
species O2 in Tissue { formula: O2, atoms: 2 }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::SpeciesProperty { binding, .. } if binding == "atoms"
    )));
}

#[test]
fn arbitrary_species_suffixes_do_not_alias_builtins() {
    let bogus = r#"
domain Tissue : Volume3D<m>
reaction R over Tissue conserves atoms { Glucose_bogus -> Glucose }
"#;
    let found = diagnostics(bogus);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::UnknownSpecies { name } if name == "Glucose_bogus"
        ) && diagnostic.diagnostic.severity == Severity::Error),
        "{found:#?}"
    );

    let domain_suffix = r#"
domain Tissue : Volume3D<m>
reaction R over Tissue conserves atoms { O2_tissue -> O2_tissue }
"#;
    assert_clean(domain_suffix);
}
