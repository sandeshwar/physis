//! Checked expressions must preserve their units, forms and statement boundaries.
use physis_physir::check::{CheckDiagnostic, DiagnosticKind, diagnose};
use physis_syntax::{format, parse};

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    diagnose(&parse(source).unwrap())
}

#[test]
fn formatted_equations_preserve_syntax_and_types() {
    for source in [
        "field f : Scalar<K> law L { f == 1<K>; -f == -1<K>; +f == f }",
        "field f : Scalar<K> law L { grad(-f) == -grad(f); grad(+f) == grad(f) }",
        "law L { let v : Vector<m/s> = (1,)<m/s> }",
        "field f : Scalar<K> law L { |(|f|)| == f; |(|f| + f)| == |(f + |f|)| }",
        "field f : Scalar<K> law L { (∫_S f) == 0<K*m²>; (∫_S f) * 2 == 0<K*m²> }",
    ] {
        let original = parse(source).unwrap();
        assert_eq!(diagnose(&original), vec![]);
        let printed = format(&original);
        let reparsed = parse(&printed).unwrap();
        assert_eq!(original, reparsed, "{printed}");
        assert_eq!(format(&reparsed), printed);
        assert_eq!(diagnose(&reparsed), vec![]);
    }
}

#[test]
fn partials_are_typed_by_their_coordinate() {
    for axis in ["x", "y", "z"] {
        let source = format!("field r : Scalar<kg/m³> law L {{ ∂r/∂{axis} == 0<kg/m^4> }}");
        assert_eq!(diagnostics(&source), vec![]);
    }
    let density = "field r : Scalar<kg/m³> law L conserves mass { ∂r/∂t == 0<kg/(m³*s)> }";
    assert_eq!(diagnostics(density), vec![]);
    let space = diagnostics(&density.replace("∂t", "∂x"));
    assert!(
        space
            .iter()
            .any(|d| matches!(d.kind, DiagnosticKind::DimensionMismatch { .. }))
    );
    // This equation really has the units of mass density per time. It still
    // cannot support a time-derivative claim because it differentiates in x.
    let flux = "field j : Scalar<kg/(m²*s)> law L conserves mass { ∂j/∂x == 0<kg/(m³*s)> }";
    let found = diagnostics(flux);
    assert_eq!(found.len(), 1);
    assert!(matches!(
        found[0].kind,
        DiagnosticKind::ConservationMissing { .. }
    ));
    assert!(
        diagnostics(&density.replace("∂t", "∂unknown"))
            .iter()
            .any(|d| d
                .diagnostic
                .message
                .contains("unsupported derivative variable"))
    );
}

#[test]
fn initializer_form_units_and_symbols_are_checked() {
    for source in [
        "field initial : Scalar<K> = 5<Pa>",
        "body Ball : RigidBody<Steel> { field T : Scalar<K> over self = 1<s> }",
    ] {
        assert!(
            diagnostics(source)
                .iter()
                .any(|d| matches!(d.kind, DiagnosticKind::DimensionMismatch { .. }))
        );
    }
    for source in [
        "field v : Vector<m/s> = 0<m/s>",
        "field t : Scalar<K> = (1,2)<K>",
    ] {
        assert!(
            diagnostics(source)
                .iter()
                .any(|d| matches!(d.kind, DiagnosticKind::TopologicalForm { .. }))
        );
    }
    assert!(
        diagnostics("field x : Scalar<K> = missing")
            .iter()
            .any(|d| matches!(d.kind, DiagnosticKind::UndefinedReference { .. }))
    );
    assert!(!diagnostics("field v : Vector<m/s> = (1<m/s>, 2<K>)").is_empty());
    for source in [
        "field t : Scalar<K> = 5",
        "field v : Vector<m/s> = (0,0)",
        "field v : Vector<m/s> = (1<m/s>, 2<cm/s>)",
        "field v : Vector<m/s> = (1, +2<cm/s>)",
        "field s : Scalar<m> = 5<mm>",
    ] {
        assert_eq!(diagnostics(source), vec![]);
    }
}

#[test]
fn reaction_domains_and_both_sides_are_checked_independently() {
    let found =
        diagnostics("domain D : Volume2D<m> reaction R over Forgotten { Missing -> 0.5 O2 }");
    assert!(found.iter().any(
        |d| matches!(&d.kind, DiagnosticKind::UndefinedReference {name} if name == "Forgotten")
    ));
    assert!(
        found
            .iter()
            .any(|d| matches!(d.kind, DiagnosticKind::UnknownSpecies { .. }))
    );
    assert!(
        found
            .iter()
            .any(|d| matches!(d.kind, DiagnosticKind::BadCoefficient { .. }))
    );
}

#[test]
fn interface_translation_reports_invalid_subexpressions() {
    let hot = include_str!("../../../examples/hot_sphere_2d.phys");
    let tissue = include_str!("../../../examples/tissue_oxygen_2d.phys");
    for source in [
        hot.replace("Sphere.vel +", "(3, 1)<m/s> + 1<K> +"),
        hot.replace("sigma · n_out", "missing · n_out"),
        hot.replace("∫_S traction dA", "∫_S unknown dA"),
        tissue.replace("flux(O2_tissue)", "flux(1<K>)"),
    ] {
        let found = diagnostics(&source);
        assert!(
            found
                .iter()
                .any(|d| matches!(d.declaration.as_str(), "FluidSolid" | "CapillaryWall")),
            "{found:?}"
        );
    }
}

#[test]
fn recursive_properties_report_a_cycle_without_aborting_the_checker() {
    for source in [
        "material Water { rho: Water.rho } field r : Scalar<kg/m³> = Water.rho",
        "material A { k: B.k + 1<K> } material B { k: abs(A.k) } field t : Scalar<K> = A.k",
        "material A { k: A.k } law L(m: A) { m.k == 0<K> }",
        "body B : RigidBody<Steel> { vel: -B.vel } field v : Vector<m/s> = B.vel",
    ] {
        assert!(
            diagnostics(source)
                .iter()
                .any(|d| d.diagnostic.message.contains("recursive member reference")),
            "{source}"
        );
    }
    let reused = "material A { offset: 1<K> + 1<K> } field t : Scalar<K> = A.offset + A.offset";
    assert_eq!(diagnostics(reused), vec![]);
}

#[test]
fn ambiguous_declarations_and_bindings_are_rejected_in_their_own_scopes() {
    let heat = include_str!("../../../examples/conduction_2d.phys");
    let duplicate = heat.replace("rho0: 998.0", "rho0: 10<kg/m³>, rho0: 998.0");
    for (name, source) in [
        ("rho0", duplicate.as_str()),
        ("Water", "material Water {} material Water {}"),
        ("T", "field T : Scalar<K> field T : Scalar<Pa>"),
        ("a", "law L { let a = 1; let a = 2; a == 2 }"),
        ("timestep", "solve L for 1<s> { timestep: 1; timestep: 2 }"),
        ("A", "object A {} object A {}"),
        ("S", "scene S for 1<s> {} scene S for 1<s> {}"),
    ] {
        assert!(
            diagnostics(source).iter().any(|d| matches!(&d.kind,
                DiagnosticKind::DuplicateName { name: found } if found == name
            )),
            "{source}"
        );
    }
    assert_eq!(
        diagnostics("material A { k: 1<W/(m*K)> } material B { k: 2<W/(m*K)> }"),
        vec![]
    );
    assert_eq!(diagnostics("object A {} scene A for 1<s> {}"), vec![]);
    let mixed = diagnostics("object A {} material A {}");
    assert_eq!(mixed.len(), 1);
    assert_eq!(mixed[0].kind, DiagnosticKind::MixedModule);
    let tissue = include_str!("../../../examples/tissue_oxygen_2d.phys");
    assert_eq!(diagnostics(tissue), vec![]);
}
