//! Typed checks for the remaining declaration properties: text labels,
//! numeric property aliases, species and reaction references, constitutive
//! targets and known surrogate arguments.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, check, diagnose};
use physis_syntax::parse;

fn items(source: &str) -> Vec<physis_syntax::Item> {
    parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"))
}

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    diagnose(&items(source))
}

fn has_kind(source: &str, predicate: impl Fn(&DiagnosticKind) -> bool) -> bool {
    diagnostics(source)
        .iter()
        .any(|found| predicate(&found.kind))
}

const CLEAN_MODULE: &str = r#"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1), title: "test tank"]
material Steel {
    title: "steel at {T_ref}",
    label: "structural steel",
    name: "Steel",
    units: "SI",
    rho: 7850.0<kg/m^3>, youngs: 200.0<GPa>, poisson: 0.3,
    viscosity: 1.0e-3<Pa*s>, dynamic_viscosity: 1.0e-3<Pa*s>,
    diffusivity: 1.0e-5<m^2/s>, D: 1.0e-5<m^2/s>,
    phase Solid {
        rho: 7850.0<kg/m^3>,
        title: "solid steel"
    }
}
species O2_tissue in Tank { formula: O2, label: "oxygen", diffusivity: 2.0e-9<m^2/s> }
reaction Respire over Tank conserves atoms {
    O2_tissue -> O2_tissue
    activation_energy: 40.0<kJ/mol>
    rate: mass_action(k: 1.0e10<1/s>)
}
body Ball : RigidBody<Steel> {
    shape: Sphere3D(radius: 1<cm>), pos: (0.5, 0.5, 0.5)<m>,
    label: "ball", name: "Ball"
}
population Colony : Agents<O2_tissue> over Tank {
    species: O2_tissue, count: 100, birth: 0.5<1/s>, title: "colony"
}
solve Growth for 1.0<s> {
    surrogate Respire via learned_operator(error_bound: 1e-3, enforce_conservation: true)
    target: gpu_auto(precision: f32, tolerance: 1e-4)
}
"#;

#[test]
fn text_and_alias_properties_check_clean() {
    assert_eq!(check(&items(CLEAN_MODULE)), Vec::new());
}

#[test]
fn non_string_text_properties_are_reported() {
    let material = CLEAN_MODULE.replace("title: \"steel at {T_ref}\"", "title: 42");
    assert!(has_kind(&material, |kind| matches!(
        kind,
        DiagnosticKind::BindingType { binding, .. } if binding == "title"
    )));
    let phase = CLEAN_MODULE.replace("title: \"solid steel\"", "title: 42");
    assert!(has_kind(&phase, |kind| matches!(
        kind,
        DiagnosticKind::BindingType { binding, .. } if binding == "title"
    )));
    let formula = CLEAN_MODULE.replace("formula: O2", "formula: 42");
    assert!(has_kind(&formula, |kind| matches!(
        kind,
        DiagnosticKind::BindingType { binding, .. } if binding == "formula"
    )));
    let body = CLEAN_MODULE.replace("label: \"ball\"", "label: 42");
    assert!(has_kind(&body, |kind| matches!(
        kind,
        DiagnosticKind::BodyProperty { property, .. } if property == "label"
    )));
    let population = CLEAN_MODULE.replace("title: \"colony\"", "title: 42");
    assert!(has_kind(&population, |kind| matches!(
        kind,
        DiagnosticKind::PopulationProperty { property, .. } if property == "title"
    )));
    let domain = CLEAN_MODULE.replace("title: \"test tank\"", "title: 42");
    assert!(has_kind(&domain, |kind| matches!(
        kind,
        DiagnosticKind::DomainAttribute { attribute, .. } if attribute == "title"
    )));
}

#[test]
fn numeric_property_aliases_are_typed() {
    for (original, broken, binding) in [
        ("youngs: 200.0<GPa>", "youngs: 200.0<m>", "youngs"),
        ("poisson: 0.3", "poisson: 0.3<m>", "poisson"),
        ("viscosity: 1.0e-3<Pa*s>", "viscosity: 1<m>", "viscosity"),
        (
            "dynamic_viscosity: 1.0e-3<Pa*s>",
            "dynamic_viscosity: 1<m>",
            "dynamic_viscosity",
        ),
        (
            "diffusivity: 1.0e-5<m^2/s>",
            "diffusivity: 1<m>",
            "diffusivity",
        ),
    ] {
        let source = CLEAN_MODULE.replace(original, broken);
        assert!(
            has_kind(&source, |kind| matches!(
                kind,
                DiagnosticKind::BindingDimension { binding: found, .. } if found == binding
            )),
            "expected a dimension error for `{binding}`"
        );
    }
    let species = CLEAN_MODULE.replace("diffusivity: 2.0e-9<m^2/s>", "diffusivity: 2.0e-9<m>");
    assert!(has_kind(&species, |kind| matches!(
        kind,
        DiagnosticKind::BindingDimension { binding, .. } if binding == "diffusivity"
    )));
}

#[test]
fn undeclared_species_and_reaction_targets_are_reported() {
    let domain = CLEAN_MODULE.replace("species O2_tissue in Tank", "species O2_tissue in Nowhere");
    assert!(has_kind(&domain, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "Nowhere"
    )));
    let over = CLEAN_MODULE.replace(
        "reaction Respire over Tank",
        "reaction Respire over Nowhere",
    );
    assert!(has_kind(&over, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "Nowhere"
    )));
}

#[test]
fn rate_law_references_are_resolved() {
    let missing_energy = r#"
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
reaction R over Tissue conserves atoms {
    A -> B
    activation_energy: 40.0<kJ/mol>
    rate: arrhenius(A: 1.0e10<1/s>, Ea: missing_energy)
}
"#;
    assert!(has_kind(&missing_energy, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "missing_energy"
    )));
    let source = r#"
domain Tissue : Volume3D<m>
reaction Uptake over Tissue {
    O2 -> O2
    rate: michaelis_menten(Vmax: 1.0<mol/(m^3*s)>, Km: 0.1<mol/m^3>, substrate: Nowhere)
}
"#;
    assert!(has_kind(source, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "Nowhere"
    )));
}

#[test]
fn a_constitutive_target_must_be_declared() {
    let source = r#"
material Steel {
    rho: 7850.0<kg/m^3>,
    constitutive k = 45.0<W/(m*K)>
}
"#;
    assert!(has_kind(source, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "k"
    )));
}

#[test]
fn known_surrogate_arguments_are_typed() {
    let bool_source = CLEAN_MODULE.replace("enforce_conservation: true", "enforce_conservation: 1");
    assert!(has_kind(&bool_source, |kind| matches!(
        kind,
        DiagnosticKind::InvalidSolveSetting { setting } if setting == "surrogate"
    )));
    let bound_source = CLEAN_MODULE.replace("error_bound: 1e-3", "error_bound: 1<m>");
    assert!(has_kind(&bound_source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
    )));
    let negative_source = CLEAN_MODULE.replace("error_bound: 1e-3", "error_bound: -1e-3");
    assert!(has_kind(&negative_source, |kind| matches!(
        kind,
        DiagnosticKind::Dimensional { .. }
    )));
}
