//! Typed checks for the known properties of `body` declarations.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, check, diagnose};
use physis_syntax::parse;

fn items(source: &str) -> Vec<physis_syntax::Item> {
    parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"))
}

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    diagnose(&items(source))
}

fn has_property(source: &str, property: &str) -> bool {
    diagnostics(source).iter().any(|found| {
        matches!(
            &found.kind,
            DiagnosticKind::BodyProperty { property: name, .. } if name == property
        )
    })
}

const RIGID_BODY_2D: &str = r#"
domain Tank : Volume2D<m> [box: (0..2, 0..2)]
body Disc : RigidBody<Steel> {
    shape: Circle2D(radius: 5<cm>), pos: (1.0, 1.0)<m>,
    vel: (0.1, 0)<m/s>, omega: 1<rad/s>,
    gravity: (0, -9.81)<m/s^2>
}
"#;

const RIGID_BODY_3D: &str = r#"
domain Tank : Volume3D<m> [box: (0..2, 0..2, 0..2)]
body Ball : RigidBody<Steel> {
    shape: Sphere3D(radius: 5<cm>), pos: (1.0, 1.0, 1.0)<m>,
    vel: (0.1, 0, 0)<m/s>, omega: (0, 0, 1)<rad/s>,
    gravity: (0, -9.81, 0)<m/s^2>
}
"#;

const PLASTIC_BODY: &str = r#"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1)]
material Steel { rho: 7850.0<kg/m^3>, E: 200.0<GPa>, nu: 0.3 }
body Bar : SoftBody<Steel> {
    shape: Box3D(size: (0.2, 0.2, 0.4)<m>), pos: (0.5, 0.5, 0.5)<m>,
    spacing: 0.02<m>, max_stretch: 2,
    yield_stress: 1000<Pa>, hardening: 50<Pa>,
    grip_velocity: 0.02<m/s>, load_axis: z
}
"#;

const DAMAGE_FLUID_BODY: &str = r#"
domain Tank : Volume3D<m> [box: (0..1, 0..1, 0..1)]
material Rubber { rho: 1100.0<kg/m^3>, mu: 1.0<Pa*s> }
body Block : SoftBody<Rubber> {
    shape: Box3D(size: (0.2, 0.2, 0.2)<m>), pos: (0.5, 0.5, 0.5)<m>,
    fracture_strength: 200<Pa>, fracture_energy: 1.6<J/m^2>,
    fracture_band: 0.05<m>, fluid: Rubber, gravity: (0, 0, -9.81)<m/s^2>
}
"#;

#[test]
fn valid_rigid_body_properties_check_clean() {
    assert_eq!(check(&items(RIGID_BODY_2D)), Vec::new());
    assert_eq!(check(&items(RIGID_BODY_3D)), Vec::new());
}

#[test]
fn valid_soft_body_properties_check_clean() {
    assert_eq!(check(&items(PLASTIC_BODY)), Vec::new());
    assert_eq!(check(&items(DAMAGE_FLUID_BODY)), Vec::new());
}

#[test]
fn the_property_aliases_check_clean() {
    let source = PLASTIC_BODY
        .replace("yield_stress", "sigma_y")
        .replace("grip_velocity", "pull_velocity");
    assert_eq!(diagnostics(&source), Vec::new());
    let source = DAMAGE_FLUID_BODY
        .replace("fracture_strength", "f_t")
        .replace("fracture_energy", "G_c");
    assert_eq!(diagnostics(&source), Vec::new());
}

#[test]
fn a_wrong_dimension_is_reported_for_each_known_property() {
    let cases = [
        (
            RIGID_BODY_2D,
            "gravity: (0, -9.81)<m/s^2>",
            "gravity: (0, -9.81)<m/s>",
            "gravity",
        ),
        (
            RIGID_BODY_2D,
            "vel: (0.1, 0)<m/s>",
            "vel: (0.1, 0)<m>",
            "vel",
        ),
        (RIGID_BODY_2D, "omega: 1<rad/s>", "omega: 1<m/s>", "omega"),
        (
            PLASTIC_BODY,
            "spacing: 0.02<m>",
            "spacing: 0.02<s>",
            "spacing",
        ),
        (
            PLASTIC_BODY,
            "max_stretch: 2",
            "max_stretch: 2<m>",
            "max_stretch",
        ),
        (
            PLASTIC_BODY,
            "yield_stress: 1000<Pa>",
            "yield_stress: 1000<J>",
            "yield_stress",
        ),
        (
            PLASTIC_BODY,
            "hardening: 50<Pa>",
            "hardening: 50<N>",
            "hardening",
        ),
        (
            PLASTIC_BODY,
            "grip_velocity: 0.02<m/s>",
            "grip_velocity: 0.02<m>",
            "grip_velocity",
        ),
        (
            DAMAGE_FLUID_BODY,
            "fracture_strength: 200<Pa>",
            "fracture_strength: 200<N>",
            "fracture_strength",
        ),
        (
            DAMAGE_FLUID_BODY,
            "fracture_energy: 1.6<J/m^2>",
            "fracture_energy: 1.6<Pa>",
            "fracture_energy",
        ),
        (
            DAMAGE_FLUID_BODY,
            "fracture_band: 0.05<m>",
            "fracture_band: 0.05<s>",
            "fracture_band",
        ),
    ];
    for (base, original, broken, property) in cases {
        let source = base.replace(original, broken);
        assert!(
            has_property(&source, property),
            "expected a `{property}` diagnostic for:\n{source}\nGot: {:#?}",
            diagnostics(&source)
        );
    }
}

#[test]
fn a_scalar_gravity_is_rejected() {
    let source = RIGID_BODY_2D.replace("gravity: (0, -9.81)<m/s^2>", "gravity: 9.81<m/s^2>");
    assert!(has_property(&source, "gravity"));
}

#[test]
fn an_unknown_fluid_material_is_an_undefined_reference() {
    let source = DAMAGE_FLUID_BODY.replace("fluid: Rubber", "fluid: Unobtainium");
    let found = diagnostics(&source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::UndefinedReference { name } if name == "Unobtainium"
        )),
        "{found:#?}"
    );
}

#[test]
fn a_non_name_fluid_or_load_axis_is_rejected() {
    let fluid = DAMAGE_FLUID_BODY.replace("fluid: Rubber", "fluid: 1");
    assert!(has_property(&fluid, "fluid"));
    let axis = PLASTIC_BODY.replace("load_axis: z", "load_axis: q");
    assert!(has_property(&axis, "load_axis"));
}
