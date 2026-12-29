//! The negative corpus: each snippet seeds exactly one mistake and the checker
//! must produce the corresponding typed diagnostic.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, diagnose};
use physis_syntax::parse;

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    let items = parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"));
    diagnose(&items)
}

fn line_column(source: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(source.len());
    let mut line = 1;
    let mut column = 1;
    for (index, ch) in source.char_indices() {
        if index >= clamped {
            break;
        }
        if ch == '\n' {
            line += 1;
            column = 1;
        } else {
            column += 1;
        }
    }
    (line, column)
}

fn contains(source: &str, predicate: impl Fn(&DiagnosticKind) -> bool) -> bool {
    diagnostics(source)
        .iter()
        .any(|found| predicate(&found.kind))
}

#[test]
fn a_string_where_a_material_quantity_is_expected_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: "heavy", title: "a label" }
"#;
    let found = diagnostics(source);
    let error = found
        .iter()
        .find(|diagnostic| diagnostic.declaration == "Water")
        .expect("the string-valued binding is reported");
    assert!(
        error.diagnostic.message.contains("rho0")
            && error.diagnostic.message.contains("not a string"),
        "{}",
        error.diagnostic.message
    );
}

#[test]
fn a_string_where_a_body_quantity_is_expected_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m^3> }
body Ball : RigidBody<Water> {
    shape: Sphere3D(radius: 1<m>),
    pos: (0, 0, 0)<m>,
    gravity: "down"
}
"#;
    let found = diagnostics(source);
    let error = found
        .iter()
        .find(|diagnostic| diagnostic.declaration == "Ball")
        .expect("the string-valued body property is reported");
    assert!(
        error.diagnostic.message.contains("gravity")
            && error.diagnostic.message.contains("not a string"),
        "{}",
        error.diagnostic.message
    );
}

#[test]
fn a_string_in_a_law_is_not_a_term() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Bad over Tank { T == "hot" }
"#;
    let found = diagnostics(source);
    assert!(
        found
            .iter()
            .any(|diagnostic| diagnostic.diagnostic.message.contains("not a term")),
        "{found:#?}"
    );
}

#[test]
fn material_phases_are_typed_and_distinct() {
    let valid = "\
material Water {
    rho0: 998.0<kg/m³>
    phase Solid { rho: 920.0<kg/m³>, cp: 2100.0<J/(kg*K)> }
    phase Gas { rho: 1.2<kg/m³>, k: 0.025<W/(m*K)> }
}
";
    assert_eq!(diagnostics(valid), Vec::new());

    let bad_binding = "\
material Water {
    phase Solid { rho: 920.0<s> }
}
";
    let found = diagnostics(bad_binding);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::BindingDimension { binding, .. } if binding == "rho"
        )),
        "{found:#?}"
    );

    let duplicate = "\
material Water {
    phase Solid { rho: 920.0<kg/m³> }
    phase Solid { rho: 900.0<kg/m³> }
}
";
    let found = diagnostics(duplicate);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::DuplicatePhase { phase } if phase == "Solid"
        )),
        "{found:#?}"
    );
}

#[test]
fn constitutive_equations_are_typed_against_their_targets() {
    let valid = "\
material Steel {
    rho0: 7850.0<kg/m³>,
    k0: 45.0<W/(m*K)>,
    T_ref: 293.15<K>,
    k: 45.0<W/(m*K)>,
    constitutive k = k0 * (1.0 + 0.001<1/K> * (T - T_ref))
    phase Solid {
        cp: 490.0<J/(kg*K)>,
        cp0: 490.0<J/(kg*K)>,
        constitutive cp = cp0 * (T / T_ref)
    }
}
";
    assert_eq!(diagnostics(valid), Vec::new());

    let mismatch = "\
material Steel {
    k: 45.0<W/(m*K)>,
    constitutive k = 1.0<Pa*s>
}
";
    let found = diagnostics(mismatch);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::ConstitutiveDimension { target, .. } if target == "k"
        )),
        "{found:#?}"
    );

    let phase_mismatch = "\
material Steel {
    phase Solid {
        cp: 490.0<J/(kg*K)>,
        constitutive cp = 490.0<K>
    }
}
";
    let found = diagnostics(phase_mismatch);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::ConstitutiveDimension { target, .. } if target == "cp"
        )),
        "{found:#?}"
    );
}

#[test]
fn a_phase_must_be_declared_to_be_referenced() {
    let valid = "\
domain Tank : Volume3D<m>
material Water {
    phase Solid { rho: 920.0<kg/m³> }
}
law Density(m: Water) over Tank {
    m.Solid.rho == 920.0<kg/m³>
}
";
    assert_eq!(diagnostics(valid), Vec::new());

    let invalid = valid.replace("m.Solid.rho", "m.Gas.rho");
    let found = diagnostics(&invalid);
    assert!(
        found
            .iter()
            .any(|diagnostic| diagnostic.diagnostic.message.contains("Gas")),
        "{found:#?}"
    );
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
fn an_angle_does_not_unify_with_a_plain_number() {
    let source = r#"
domain Tank : Volume3D<m>
law Turn over Tank { 1<rad> == 1 }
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
fn conserves_energy_accepts_both_balance_sign_conventions() {
    for equation in [
        "m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T)",
        "m.rho0 * m.cp * ∂T/∂t == -(∇ · (m.k * ∇T))",
        "m.rho0 * m.cp * ∂T/∂t + ∇ · (m.k * ∇T) == 0<W/m³>",
    ] {
        let source = format!(
            r#"
domain Tank : Volume3D<m>
material Water {{ rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }}
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Balanced(m: Water) over Tank conserves energy {{
    {equation}
}}
"#
        );
        assert_eq!(diagnostics(&source), Vec::new(), "{equation}");
    }
}

#[test]
fn a_source_alongside_a_matching_divergence_is_still_rejected() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Fake(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T) + 12345<W/m³>
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::ConservationSource { quantity } if quantity == "energy"
        )),
        "{found:#?}"
    );
}

#[test]
fn auxiliary_equations_do_not_make_a_conserving_law_a_source() {
    let source = r#"
domain Tank : Volume2D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)>, T_ref: 293.15<K> }
field v : Vector<m/s> @Edge over Tank = (0, 0)<m/s>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Heat(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * (∂T/∂t + v · ∇T) == ∇ · (m.k * ∇T)
    let vx : Scalar<m/s> = v[0]
    let alpha : Scalar<m²/s> = m.k / (m.rho0 * m.cp)
    vx == 0<m/s>
    alpha == 1.437e-7<m²/s>
    T == 293.15<K>
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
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
fn conserves_with_a_boundary_surface_integral_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
field q : Flux<W/m²> @Face over Tank = 1<W/m²>
law Fake(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T)
    ∫_S q dA == 0<W>
}
"#;
    let found = diagnostics(source);
    let boundary = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::ConservationBoundary { quantity, .. } if quantity == "energy"
            )
        })
        .expect("a boundary term is reported");
    assert!(
        boundary.diagnostic.message.contains("boundary"),
        "{}",
        boundary.diagnostic.message
    );
}

#[test]
fn a_boundary_flux_of_a_different_symbol_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
field J : Flux<W/m²> @Face over Tank = 1<W/m²>
field q : Flux<W/m²> @Face over Tank = 1<W/m²>
law Fake(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · J
    ∫_S q dA == 0<W>
}
"#;
    let found = diagnostics(source);
    let mismatch = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::ConservationFluxSymbol { quantity, .. } if quantity == "energy"
            )
        })
        .expect("a mismatched boundary flux name is reported");
    assert!(
        mismatch.diagnostic.message.contains("boundary flux"),
        "{}",
        mismatch.diagnostic.message
    );
}

#[test]
fn divergences_with_different_flux_symbols_are_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)> }
field T : Scalar<K> @Cell over Tank = 293.15<K>
field J : Flux<W/m²> @Face over Tank = 1<W/m²>
field q : Flux<W/m²> @Face over Tank = 1<W/m²>
law Fake(m: Water) over Tank conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · J - ∇ · q
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::ConservationFluxSymbol { quantity, .. } if quantity == "energy"
    )));
}

#[test]
fn two_laws_conserving_the_same_quantity_check_clean() {
    let source = r#"
domain Tank : Volume3D<m>
field e : Scalar<J/m³> @Cell over Tank = 1<J/m³>
field J : Flux<W/m²> @Face over Tank = 1<W/m²>
field q : Flux<W/m²> @Face over Tank = 1<W/m²>
law First over Tank conserves energy { ∂e/∂t == ∇ · J }
law Second over Tank conserves energy { ∂e/∂t == ∇ · q }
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
fn explicit_frames_matching_the_declaration_site_check_clean() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell [frame: eulerian] over Tank = 293.15<K>
material Steel { rho: 7850.0<kg/m³> }
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell [frame: lagrangian] over self = 600.0<K> }
law Heat over Tank { ∂T/∂t == 0<K/s> }
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn an_explicit_frame_that_contradicts_the_declaration_site_is_reported() {
    for source in [
        r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell [frame: lagrangian] over Tank = 293.15<K>
"#,
        r#"
domain Sphere : Volume3D<m>
material Steel { rho: 7850.0<kg/m³> }
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell [frame: eulerian] over self = 600.0<K> }
"#,
    ] {
        let found = diagnostics(source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::FrameViolation { detail } if detail.contains("declaration site")
            )),
            "{found:#?}"
        );
    }
}

#[test]
fn an_explicit_frame_is_honoured_by_the_derivative_check() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell [frame: lagrangian] over Tank = 293.15<K>
law Bad over Tank { ∂T/∂t == 0<K/s> }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::FrameViolation { detail } if detail.contains("∂/∂t of a Lagrangian")
        )),
        "{found:#?}"
    );
}

#[test]
fn converted_fields_check_clean_in_their_target_frames() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
material Steel { rho: 7850.0<kg/m³> }
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell over self = 600.0<K> }
law Eulerianize over Tank { ∂(eulerian(T_s))/∂t == 0<K/s> }
law Lagrangianize over Tank { D/Dt(lagrangian(T)) == 0<K/s> }
"#;
    let found = diagnostics(source);
    assert!(found.is_empty(), "{found:#?}");
}

#[test]
fn a_converted_field_used_in_the_wrong_frame_is_still_rejected() {
    for source in [
        r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Bad over Tank { ∂(lagrangian(T))/∂t == 0<K/s> }
"#,
        r#"
domain Sphere : Volume3D<m>
material Steel { rho: 7850.0<kg/m³> }
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell over self = 600.0<K> }
law Bad over Sphere { D/Dt(eulerian(T_s)) == 0<K/s> }
"#,
    ] {
        assert!(contains(source, |kind| matches!(
            kind,
            DiagnosticKind::FrameViolation { .. }
        )));
    }
}

#[test]
fn constitutive_binding_frames_accept_their_derivative() {
    let source = r#"
domain Tank : Volume3D<m>
material Steel {
    rate: 2.0<1/s> [frame: lagrangian]
    scaled: 2.0 * 1.0<W/(m*K)> [frame: lagrangian]
    phase Liquid {
        flux: 1.0<W/m²> [frame: eulerian]
    }
}
law Solid(m: Steel) over Tank {
    D/Dt(m.rate) == 0<1/s^2>
    D/Dt(m.scaled) == 0<W/(m*K*s)>
}
law Fluid(m: Steel) over Tank { ∂(m.Liquid.flux)/∂t == 0<W/(m²*s)> }
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn a_wrong_frame_derivative_of_a_constitutive_binding_is_reported() {
    for (source, expected) in [
        (
            r#"
domain Tank : Volume3D<m>
material Steel { rate: 2.0<1/s> [frame: lagrangian] }
law Bad(m: Steel) over Tank { ∂(m.rate)/∂t == 0<1/s^2> }
"#,
            "∂/∂t of a Lagrangian",
        ),
        (
            r#"
domain Tank : Volume3D<m>
material Steel { rate: 2.0<1/s> [frame: eulerian] }
law Bad(m: Steel) over Tank { D/Dt(m.rate) == 0<1/s^2> }
"#,
            "D/Dt of a Eulerian",
        ),
        (
            r#"
domain Tank : Volume3D<m>
material Steel { phase Solid { rate: 2.0<1/s> [frame: lagrangian] } }
law Bad(m: Steel) over Tank { ∂(m.Solid.rate)/∂t == 0<1/s^2> }
"#,
            "∂/∂t of a Lagrangian",
        ),
    ] {
        let found = diagnostics(source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::FrameViolation { detail } if detail.contains(expected)
            )),
            "expected `{expected}` in {found:#?}"
        );
    }
}

#[test]
fn a_no_op_frame_conversion_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Bad over Tank { eulerian(T) == 0<K> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::FrameViolation { detail } if detail.contains("no-op")
    )));
}

#[test]
fn converting_a_frame_agnostic_quantity_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
law Bad over Tank { eulerian(300.0) == 0 }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::FrameViolation { detail } if detail.contains("frame-agnostic")
    )));
}

#[test]
fn a_frame_conversion_that_breaks_dimensional_balance_is_reported() {
    let source = r#"
domain Sphere : Volume3D<m>
material Steel { rho: 7850.0<kg/m³> }
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell over self = 600.0<K> }
law Bad over Sphere { eulerian(T_s) == 0<K/s> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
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
fn a_contradictory_type_and_marker_is_a_topological_error() {
    for (ty, marker) in [
        ("Scalar", "Edge"),
        ("Vector", "Face"),
        ("Flux", "Cell"),
        ("Cell", "Edge"),
    ] {
        let source = format!(
            r#"
domain Tank : Volume3D<m>
field Bad : {ty}<K> @{marker} over Tank
"#
        );
        let found = diagnostics(&source);
        let contradiction = found
            .iter()
            .find(|found| matches!(found.kind, DiagnosticKind::TopologicalForm { .. }))
            .unwrap_or_else(|| panic!("`{ty} @{marker}` must be a topological-form error"));
        assert!(
            contradiction
                .diagnostic
                .message
                .contains(&format!("contradictory type `{ty}` and marker `@{marker}`")),
            "{}",
            contradiction.diagnostic.message
        );
    }
}

#[test]
fn a_scalar_with_an_edge_marker_names_both_forms() {
    let source = r#"
domain Tank : Volume3D<m>
field Bad : Scalar<K> @Edge over Tank
"#;
    let found = diagnostics(source);
    let contradiction = found
        .iter()
        .find(|found| matches!(found.kind, DiagnosticKind::TopologicalForm { .. }))
        .expect("`Scalar @Edge` must be a topological-form error");
    assert!(
        contradiction.diagnostic.message.contains("0-form (Point)"),
        "{}",
        contradiction.diagnostic.message
    );
    assert!(
        contradiction.diagnostic.message.contains("1-form (Edge)"),
        "{}",
        contradiction.diagnostic.message
    );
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
fn a_couple_surface_that_is_not_a_boundary_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field u : Vector<m/s> @Edge over A
field w : Vector<m/s> @Edge over B
couple Bad on S = A ∩ B { u|_S == w|_S }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleSurfaceNotBoundary { surface } if surface == "S"
        ) && diagnostic
            .diagnostic
            .message
            .contains("not the boundary")),
        "expected a surface-not-a-boundary diagnostic, got {found:#?}"
    );
}

#[test]
fn a_couple_surface_naming_an_unrelated_domain_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
domain C : Volume3D<m>
field u : Scalar<K> @Cell over A
field w : Scalar<K> @Cell over B
couple Bad on S = ∂(A ∩ C) { u|_S == w|_S }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleSurfaceUnrelatedEntity { entity } if entity == "C"
        )) && found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleSurfaceMissingEntity { entity } if entity == "B"
        )),
        "expected the unrelated surface entity and the omitted coupled domain, got {found:#?}"
    );
}

#[test]
fn a_couple_surface_intersecting_one_entity_with_itself_is_reported() {
    let source = r#"
domain A : Volume3D<m>
field u : Scalar<K> @Cell over A
couple Bad on S = ∂(A ∩ A) { u|_S == u|_S }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleSurfaceSelfIntersection { entity } if entity == "A"
        )) && found
            .iter()
            .any(|diagnostic| diagnostic.diagnostic.message.contains("two distinct")),
        "expected a self-intersection diagnostic, got {found:#?}"
    );
}

#[test]
fn a_traction_with_the_wrong_dimension_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field sigma : SymTensor<Pa> @Cell over A
couple Bad on S = ∂(A ∩ B) {
    let traction : Vector<N> = sigma · n_out
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleTractionMismatch { .. }
        ) && diagnostic
            .diagnostic
            .message
            .contains("force per area")),
        "expected a traction-dimension diagnostic, got {found:#?}"
    );
}

#[test]
fn a_sign_flipped_flux_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field T : Scalar<K> @Cell over A
field T_s : Scalar<K> @Cell over B
material Water { k: 0.6<W/(m*K)> }
material Steel { k: 45.0<W/(m*K)> }
couple Bad on S = ∂(A ∩ B) {
    (-Water.k * ∇T · n_out)|_S == (Steel.k * ∇T_s · n_out)|_S
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleFluxSignMismatch {
                left_negated: true,
                right_negated: false,
            }
        ) && diagnostic
            .diagnostic
            .message
            .contains("opposite signs")),
        "expected a sign-flipped flux diagnostic, got {found:#?}"
    );
}

#[test]
fn a_flux_with_mismatched_forms_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field T : Scalar<K> @Cell over A
field T_s : Scalar<K> @Cell over B
material Water { k: 0.6<W/(m*K)> }
material Steel { k: 45.0<W/(m*K)> }
couple Bad on S = ∂(A ∩ B) {
    (-Water.k * ∇T · n_out)|_S == (-Steel.k * ∇T_s * n_out)|_S
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleFluxFormMismatch { .. }
        ) && diagnostic
            .diagnostic
            .message
            .contains("mismatched forms")),
        "expected a flux-form diagnostic, got {found:#?}"
    );
}

#[test]
fn a_couple_flux_with_the_wrong_conserved_quantity_dimension_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
material Steel { rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)> }
field T : Scalar<K> @Cell over A
field T_s : Scalar<K> @Cell over B
field v : Vector<m/s> @Edge over A
field v_s : Vector<m/s> @Edge over B
law Fluid(m: Water) over A conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T)
}
law Solid(m: Steel) over B conserves energy {
    m.rho * m.cp * ∂T_s/∂t == ∇ · (m.k * ∇T_s)
}
couple Bad on S = ∂(A ∩ B) {
    (-Water.rho0 * v · n_out)|_S == (-Steel.rho * v_s · n_out)|_S
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleFluxMismatch { quantity, .. } if quantity == "energy"
        ) && diagnostic.diagnostic.message.contains("boundary flux")),
        "expected a conserved-flux dimension mismatch, got {found:#?}"
    );
}

#[test]
fn a_couple_flux_with_the_wrong_constitutive_symbol_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
material Steel { rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)> }
field T : Scalar<K> @Cell over A
field T_s : Scalar<K> @Cell over B
law Fluid(m: Water) over A conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T)
}
law Solid(m: Steel) over B conserves energy {
    m.rho * m.cp * ∂T_s/∂t == ∇ · (m.k * ∇T_s)
}
couple Bad on S = ∂(A ∩ B) {
    (-Water.k * ∇T · n_out)|_S == (-Water.k * ∇T_s · n_out)|_S
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleFluxSymbolMismatch { quantity, law, .. }
                if quantity == "energy" && law == "Solid"
        ) && diagnostic.diagnostic.message.contains("Water.k")),
        "expected a conserved-flux symbol mismatch, got {found:#?}"
    );
}

#[test]
fn a_couple_flux_using_a_different_named_flux_symbol_is_reported() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field e : Scalar<J/m³> @Cell over A = 1<J/m³>
field e_s : Scalar<J/m³> @Cell over B = 1<J/m³>
field J : Flux<W/m²> @Face over A = 1<W/m²>
field q : Flux<W/m²> @Face over A = 1<W/m²>
field q_s : Flux<W/m²> @Face over B = 1<W/m²>
law Left over A conserves energy { ∂e/∂t == ∇ · J }
law Right over B conserves energy { ∂e_s/∂t == ∇ · q_s }
couple Bad on S = ∂(A ∩ B) {
    (q · n_out)|_S == (q_s · n_out)|_S
}
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::CoupleFluxSymbolMismatch { quantity, expected, found, .. }
                if quantity == "energy" && expected == "J" && found == "q"
        )),
        "expected a named flux symbol mismatch, got {found:#?}"
    );
}

#[test]
fn a_couple_flux_matching_the_conserved_law_checks_clean() {
    let source = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
material Water { rho0: 998.0<kg/m³>, cp: 4184.0<J/(kg*K)>, k: 0.60<W/(m*K)> }
material Steel { rho: 7850.0<kg/m³>, cp: 490.0<J/(kg*K)>, k: 45.0<W/(m*K)> }
field T : Scalar<K> @Cell over A
field T_s : Scalar<K> @Cell over B
law Fluid(m: Water) over A conserves energy {
    m.rho0 * m.cp * ∂T/∂t == ∇ · (m.k * ∇T)
}
law Solid(m: Steel) over B conserves energy {
    m.rho * m.cp * ∂T_s/∂t == ∇ · (m.k * ∇T_s)
}
couple Good on S = ∂(A ∩ B) {
    (-Water.k * ∇T · n_out)|_S == (-Steel.k * ∇T_s · n_out)|_S
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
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
reaction Mystery over Tank { Unobtainium -> Glucose }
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

#[test]
fn an_unknown_species_is_an_error_when_a_balance_is_claimed() {
    let source = r#"
domain Tank : Volume3D<m>
reaction Mystery over Tank conserves atoms { Unobtainium -> Glucose }
"#;
    let found = diagnostics(source);
    let unknown = found
        .iter()
        .find(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::UnknownSpecies { .. }))
        .expect("unknown species is reported");
    assert_eq!(unknown.diagnostic.severity, physis_physir::Severity::Error);
}

#[test]
fn an_undeclared_suffix_does_not_alias_a_builtin_species() {
    let source = r#"
domain Tank : Volume3D<m>
reaction Mystery over Tank conserves atoms { Glucose_bogus -> Glucose }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::UnknownSpecies { name } if name == "Glucose_bogus"
        ) && diagnostic.diagnostic.severity
            == physis_physir::Severity::Error),
        "{found:#?}"
    );
}

#[test]
fn a_declared_domain_suffix_still_resolves_a_builtin_species() {
    let source = r#"
domain Tissue : Volume3D<m>
reaction Uptake over Tissue conserves atoms { O2_tissue -> O2_tissue }
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn reaction_conserves_rejects_unsupported_quantities() {
    let source = r#"
domain Tank : Volume3D<m>
reaction Respire over Tank conserves atoms, energy {
    Glucose + 6 O2 -> 6 CO2 + 6 H2O
}
"#;
    let found = diagnostics(source);
    let unsupported = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::ReactionConservation { quantity } if quantity == "energy"
            )
        })
        .expect("an unsupported reaction conservation quantity is reported");
    assert_eq!(
        unsupported.diagnostic.severity,
        physis_physir::Severity::Error
    );
}

#[test]
fn atp_has_a_real_formula_and_charge() {
    let lumped = r#"
domain Tissue : Volume3D<m>
reaction Respire over Tissue conserves atoms {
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
    assert_eq!(diagnostics(hydrolysis), Vec::new());
}

#[test]
fn species_atoms_binding_is_rejected() {
    let source = r#"
domain Tank : Volume3D<m>
species O2 in Tank { formula: O2, atoms: 2 }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::SpeciesProperty { binding, .. } if binding == "atoms"
        )),
        "{found:#?}"
    );
}

#[test]
fn charge_expressions_are_evaluated_as_integers() {
    // `1.0` and `1<1>` used to be read as zero charge, so the imbalance passed.
    for charge in ["1", "1.0", "1<1>", "2 - 1", "-2 + 3"] {
        let source = format!(
            r#"
domain Tank : Volume3D<m>
species Ion in Tank {{ formula: H, charge: {charge} }}
species Atom in Tank {{ formula: H, charge: 0 }}
reaction Bad over Tank conserves charge {{ Ion -> Atom }}
"#
        );
        assert!(
            contains(&source, |kind| matches!(
                kind,
                DiagnosticKind::ChargeImbalance { reactants, products }
                    if *reactants == 1 && *products == 0
            )),
            "charge `{charge}` should evaluate to 1"
        );
    }
}

#[test]
fn non_integer_and_dimensioned_charges_are_rejected() {
    for charge in ["1.5", "1/2", "1<m>", "\"1\""] {
        let source = format!(
            r#"
domain Tank : Volume3D<m>
species Ion in Tank {{ formula: H, charge: {charge} }}
"#
        );
        let found = diagnostics(&source);
        assert!(
            found.iter().any(|diagnostic| matches!(
                &diagnostic.kind,
                DiagnosticKind::SpeciesProperty { binding, .. } if binding == "charge"
            ) || matches!(
                &diagnostic.kind,
                DiagnosticKind::BindingDimension { binding, .. } if binding == "charge"
            ) || matches!(
                &diagnostic.kind,
                DiagnosticKind::Dimensional { .. }
            )),
            "charge `{charge}` must be rejected: {found:#?}"
        );
    }
}

#[test]
fn a_reaction_field_type_accepts_known_species() {
    let source = r#"
domain Tissue : Volume3D<m>
species Ethanol in Tissue { formula: "C2H6O", charge: 0 }
field Fermentation : Reaction<Glucose -> Ethanol> over Tissue
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn an_unknown_species_in_a_reaction_field_type_is_reported() {
    let source = r#"
domain Tissue : Volume3D<m>
field Mystery : Reaction<Glucose -> Unobtainium> over Tissue
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::UnknownSpecies { name } if name == "Unobtainium"
        )),
        "{found:#?}"
    );
}

#[test]
fn a_reaction_activation_energy_is_typed_in_joules_per_mole() {
    let source = r#"
domain Tissue : Volume3D<m>
reaction Respire over Tissue conserves atoms {
    Glucose + 6 O2 -> 6 CO2 + 6 H2O
    activation_energy: 40.0<kJ/mol>
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn an_activation_energy_with_the_wrong_dimension_is_reported() {
    let source = r#"
domain Tissue : Volume3D<m>
reaction Respire over Tissue conserves atoms {
    Glucose + 6 O2 -> 6 CO2 + 6 H2O
    activation_energy: 40.0<J>
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::BindingDimension { binding, .. } if binding == "activation_energy"
    )));
}

#[test]
fn a_reaction_rate_law_is_typed() {
    let source = r#"
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
reaction Isomerise over Tissue conserves atoms {
    A -> B
    rate: 0.5<1/s>
}
reaction IsomeriseMassAction over Tissue conserves atoms {
    A -> B
    rate: mass_action(k: 0.5<1/s>)
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn a_reaction_arrhenius_law_is_rejected_as_unsupported_by_lowering() {
    let source = r#"
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
reaction Respire over Tissue conserves atoms {
    A -> B
    activation_energy: 40.0<kJ/mol>
    rate: arrhenius(A: 1.0e10<1/s>)
}
"#;
    let found = diagnostics(source);
    let unsupported = found
        .iter()
        .find(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::RateLaw { detail } if detail.contains("arrhenius") && detail.contains("not supported")
        ))
        .unwrap_or_else(|| panic!("expected an unsupported-arrhenius diagnostic, got {found:#?}"));
    assert_eq!(
        unsupported.diagnostic.severity,
        physis_physir::Severity::Error
    );
}

#[test]
fn a_reaction_rate_with_the_wrong_dimension_is_reported() {
    let source = r#"
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
reaction Isomerise over Tissue conserves atoms {
    A -> B
    rate: 0.5<m/s>
}
"#;
    let found = diagnostics(source);
    let diagnostic = found
        .iter()
        .find(|diagnostic| {
            matches!(
                &diagnostic.kind,
                DiagnosticKind::BindingDimension { binding, .. } if binding == "rate"
            )
        })
        .unwrap_or_else(|| panic!("expected a rate-dimension diagnostic, got {found:#?}"));
    assert!(
        diagnostic.diagnostic.message.contains("1/s"),
        "{}",
        diagnostic.diagnostic.message
    );
}

#[test]
fn an_unknown_rate_law_name_is_reported() {
    let source = r#"
domain Tissue : Volume3D<m>
species A in Tissue { formula: C2H4 }
species B in Tissue { formula: C2H4 }
reaction Isomerise over Tissue conserves atoms {
    A -> B
    rate: vogel(A: 0.5<1/s>)
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::UnknownRateLaw { name } if name == "vogel"
    )));
}

#[test]
fn a_domain_attribute_with_the_wrong_dimension_is_reported() {
    let source = r#"
domain Tank : Volume2D<m> [box: (0..2, 0..2), inflow: 1<m>]
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::DimensionMismatch { .. }
        ) && diagnostic.declaration == "Tank"),
        "{found:#?}"
    );
}

#[test]
fn an_out_of_order_adaptive_range_is_reported() {
    let source = r#"
domain Tank : Volume2D<m> [box: (0..2, 0..2), adaptive: 5cm..1mm]
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::DomainAttribute { attribute, .. } if attribute == "adaptive"
        )),
        "{found:#?}"
    );
}

#[test]
fn a_material_binding_with_the_wrong_unit_is_reported() {
    let source = r#"
domain Tank : Volume2D<m> [box: (0..2, 0..2)]
material Water { rho: 1000.0<m/s> }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::BindingDimension { binding, .. } if binding == "rho"
        ) && diagnostic.declaration == "Water"),
        "{found:#?}"
    );
}

#[test]
fn a_species_binding_with_the_wrong_unit_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
species O2 in Tank { formula: O2, D: 2.0e-9<K> }
"#;
    let found = diagnostics(source);
    assert!(
        found.iter().any(|diagnostic| matches!(
            &diagnostic.kind,
            DiagnosticKind::BindingDimension { binding, .. } if binding == "D"
        ) && diagnostic.declaration == "O2"),
        "{found:#?}"
    );
}

#[test]
fn known_attributes_and_bindings_with_matching_units_check_clean() {
    let source = r#"
domain Channel : Volume2D<m> [box: (0..2, 0..1), adaptive: 1cm..5cm, inflow: 0.1<m/s>]
material Water {
    rho: 1000.0<kg/m³>, mu: 1.0e-3<Pa*s>, cp: 4184.0<J/(kg*K)>,
    k: 0.60<W/(m*K)>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>,
    E: 200.0<GPa>, nu: 0.3
}
species O2 in Channel { formula: O2, D: 2.0e-9<m²/s>, charge: 0 }
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn a_non_identity_equated_to_zero_is_still_a_dimension_error() {
    let source = r#"
domain Tank : Volume3D<m>
field v : Vector<m/s> @Edge over Tank
law Bad over Tank { ∇ · v == 0 }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
    )));
}

#[test]
fn a_wrong_inner_dimension_in_an_identity_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
field v : Vector<m> @Edge over Tank
law Bad over Tank { ∇ · (∇ × v) == 0<1/(m*s)> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
    )));
}

#[test]
fn an_identity_equated_to_a_mismatched_dimensioned_zero_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
field v : Vector<m/s> @Edge over Tank
law Bad over Tank { ∇ · (∇ × v) == 0<1/s> }
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::DimensionMismatch { .. }
    )));
}

#[test]
fn a_dimension_mismatch_carries_the_offending_statement_span() {
    let source = "domain Tank : Volume3D<m>\nlaw Broken over Tank {\n    1<m> == 1<s>\n}\n";
    let found = diagnostics(source);
    let diagnostic = found
        .iter()
        .find(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::DimensionMismatch { .. }))
        .expect("the seeded mismatch is reported");
    let span = diagnostic.diagnostic.span;
    assert!(span.start < span.end, "span must not be empty");
    assert_eq!(line_column(source, span.start), (3, 5));
    assert_eq!(&source[span.start..span.end], "1<m> == 1<s>");
}

#[test]
fn member_assignments_check_the_member_dimension() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³> }
body Sphere : RigidBody<Water> {
    shape: Sphere3D(radius: 1<cm>), pos: (0, 0, 0)<m>, vel: (0, 0, 0)<m/s>,
    omega: (0, 0, 0)<rad/s>
}
field T : Scalar<K> @Cell over Tank = 300.0<K>
law Fill(m: Water) over Tank {
    m.rho0 = 1000.0<kg/m³>
    m.rho0 += 1.0<kg/m³>
    m.rho0 -= 1.0<kg/m³>
}
couple Interface on S = ∂(Tank ∩ Sphere) {
    T|_S == 300.0<K>
    Sphere.ext_force = (0, 0, 0)<N>
    Sphere.ext_force += (1, 0, 0)<N>
    Sphere.ext_force -= (1, 0, 0)<N>
}
"#;
    assert_eq!(diagnostics(source), Vec::new());
}

#[test]
fn an_unknown_material_member_target_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³> }
law Bad(m: Water) over Tank {
    m.pressure = 101325.0<Pa>
}
"#;
    let found = diagnostics(source);
    let issue = found
        .iter()
        .find(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::UndefinedReference { .. }))
        .expect("the unknown member is reported");
    assert!(
        issue
            .diagnostic
            .message
            .contains("has no member `pressure`"),
        "{}",
        issue.diagnostic.message
    );
}

#[test]
fn an_unknown_body_member_target_is_reported() {
    let source = r#"
domain Tank : Volume3D<m>
material Steel { rho: 7850.0<kg/m³> }
body Sphere : RigidBody<Steel> {
    shape: Sphere3D(radius: 1<cm>), pos: (0, 0, 0)<m>, vel: (0, 0, 0)<m/s>,
    omega: (0, 0, 0)<rad/s>
}
couple Interface on S = ∂(Tank ∩ Sphere) {
    Sphere.acceleration = (0, 0, 0)<m/s^2>
}
"#;
    let found = diagnostics(source);
    let issue = found
        .iter()
        .find(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::UndefinedReference { .. }))
        .expect("the unknown member is reported");
    assert!(
        issue
            .diagnostic
            .message
            .contains("has no member `acceleration`"),
        "{}",
        issue.diagnostic.message
    );
}

#[test]
fn member_assignments_check_the_target_dimension() {
    let source = r#"
domain Tank : Volume3D<m>
material Water { rho0: 998.0<kg/m³> }
law Bad(m: Water) over Tank {
    m.rho0 = 1.0<m>
    m.rho0 += 1.0<s>
    m.rho0 -= 1.0<K>
}
"#;
    let found = diagnostics(source);
    let mismatches: Vec<_> = found
        .iter()
        .filter(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::DimensionMismatch { .. }))
        .collect();
    assert_eq!(mismatches.len(), 3, "{found:#?}");
    for issue in mismatches {
        assert!(
            issue
                .diagnostic
                .message
                .contains("assignment to `m.rho0` has dimension"),
            "{}",
            issue.diagnostic.message
        );
        assert!(
            issue.diagnostic.message.contains("but the value has"),
            "{}",
            issue.diagnostic.message
        );
    }
}

#[test]
fn a_binding_mismatch_inside_an_expression_carries_the_offending_term_span() {
    let source = "material Water {\n    rho0: 1.0<kg/m^3> + 2.0<s>\n}\n";
    let found = diagnostics(source);
    let diagnostic = found
        .iter()
        .find(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::Dimensional { .. }))
        .expect("the seeded mismatch is reported");
    let span = diagnostic.diagnostic.span;
    assert_eq!(line_column(source, span.start), (2, 11));
    assert_eq!(&source[span.start..span.end], "1.0<kg/m^3> + 2.0<s>");
}

#[test]
fn an_equation_mismatch_inside_an_expression_carries_the_offending_term_span() {
    let source = r#"domain Tank : Volume3D<m>
field T : Scalar<K> @Cell over Tank = 293.15<K>
law Bad over Tank {
    T == 1<K> + 1<s>
}
"#;
    let found = diagnostics(source);
    let diagnostic = found
        .iter()
        .find(|diagnostic| matches!(diagnostic.kind, DiagnosticKind::Dimensional { .. }))
        .expect("the seeded mismatch is reported");
    let span = diagnostic.diagnostic.span;
    assert_eq!(line_column(source, span.start), (4, 10));
    assert_eq!(&source[span.start..span.end], "1<K> + 1<s>");
}

#[test]
fn zero_identity_check_rejects_nonzero_functions_and_division_by_zero() {
    for expr in [
        "exp(0) * 1<K>",
        "cos(0) * 1<K>",
        "ln(0) * 1<K>",
        "log(0) * 1<K>",
        "1<K> / 0",
        "1<K> * 0^(-1)",
    ] {
        let source = format!("domain Tank : Volume2D<m>\nlaw Bad over Tank {{ 0 == {expr} }}\n");
        assert!(
            !diagnostics(&source).is_empty(),
            "{expr} must not pass dimensional check via identity_zero_matches"
        );
    }
}

#[test]
fn huge_reaction_order_reports_rate_law_error_instead_of_panicking() {
    let source = r#"
domain Tank : Volume3D<m>
species A in Tank { formula: H2 }
reaction Huge over Tank {
    3074457345618258604 A -> 3074457345618258604 A
    rate: mass_action(k: 1.0<1/s>)
}
"#;
    assert!(contains(source, |kind| matches!(
        kind,
        DiagnosticKind::RateLaw { detail } if detail.contains("too large") || detail.contains("overflow")
    )));
}

#[test]
fn stoichiometry_overflow_reports_error_instead_of_saturating() {
    let huge = i128::MAX / 2 + 1;
    let source = format!(
        r#"
domain Tank : Volume3D<m>
species A in Tank {{ formula: H2 }}
reaction Overflow over Tank {{
    {huge} A -> {huge} A
}}
"#
    );
    assert!(contains(&source, |kind| matches!(
        kind,
        DiagnosticKind::Dimensional { detail } if detail.contains("overflow")
    )));
}

#[test]
fn conservation_sign_message_and_multiple_rates_and_product_divergence() {
    let product_div = r#"
domain Tank : Volume3D<m>
field e : Scalar<J/m³> @Cell over Tank = 1<J/m³>
field J : Flux<W/m²> @Face over Tank = 1<W/m²>
field f : Scalar<1> @Cell over Tank = 1
law Bad over Tank conserves energy {
    ∂e/∂t == f * (∇ · J)
}
"#;
    assert!(contains(product_div, |kind| matches!(
        kind,
        DiagnosticKind::ConservationSource { quantity } if quantity == "energy"
    )));

    let conflicting_rates = r#"
domain Tank : Volume3D<m>
field e1 : Scalar<J/m³> @Cell over Tank = 1<J/m³>
field e2 : Scalar<J/m³> @Cell over Tank = 1<J/m³>
field J : Flux<W/m²> @Face over Tank = 1<W/m²>
law Bad over Tank conserves energy {
    ∂e1/∂t - ∂e2/∂t == ∇ · J
}
"#;
    let found = diagnostics(conflicting_rates);
    let sign = found
        .iter()
        .find(|d| matches!(&d.kind, DiagnosticKind::ConservationSign { quantity } if quantity == "energy"))
        .expect("ConservationSign expected");
    assert!(
        sign.diagnostic.message.contains("contradictory signs"),
        "{}",
        sign.diagnostic.message
    );
}

#[test]
fn couple_reports_translation_errors_and_frame_violations_and_sub_negation() {
    let bad_let = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field T : Scalar<K> @Cell over A
field T_s : Scalar<K> @Cell over B
couple Bad on S = ∂(A ∩ B) {
    let broken : Scalar<K> = missing_name
    T|_S == T_s|_S
}
"#;
    assert!(contains(bad_let, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "missing_name"
    )));

    let bad_eq = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field T : Scalar<K> @Cell over A
field T_s : Scalar<K> @Cell over B
couple Bad on S = ∂(A ∩ B) {
    T|_S == T_s|_S + missing_rhs
}
"#;
    assert!(contains(bad_eq, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "missing_rhs"
    )));

    let sub_flux = r#"
domain A : Volume3D<m>
domain B : Volume3D<m>
field a : Scalar<W/m²> @Cell over A
field b : Scalar<W/m²> @Cell over B
couple Ok on S = ∂(A ∩ B) {
    (-(a - b) * n_out)|_S == ((b - a) * n_out)|_S
}
"#;
    assert!(
        !contains(sub_flux, |kind| matches!(
            kind,
            DiagnosticKind::CoupleFluxSignMismatch { .. }
        )),
        "-(a - b) and (b - a) must not be falsely flagged as opposite signs: {:#?}",
        diagnostics(sub_flux)
    );
}

#[test]
fn function_preserves_frame_and_catches_mixing_and_sequential_let() {
    let mixed = r#"
domain Tank : Volume2D<m>
material Steel { rho: 7850<kg/m³> }
field T : Scalar<K> @Cell over Tank = 300<K>
body Ball : RigidBody<Steel> { field T_s : Scalar<K> @Cell over self = 300<K> }
function mix(a, b) = a + b
law Bad over Tank {
    mix(T, Ball.T_s) == 0<K>
}
"#;
    assert!(contains(mixed, |kind| matches!(
        kind,
        DiagnosticKind::FrameViolation { .. }
    )));

    let forward_let = r#"
domain Tank : Volume2D<m>
law Bad over Tank {
    let a : Scalar<K> = b
    let b : Scalar<K> = 1<K>
    a == b
}
"#;
    assert!(contains(forward_let, |kind| matches!(
        kind,
        DiagnosticKind::UndefinedReference { name } if name == "b"
    )));
}

#[test]
fn constitutive_units_body_quantity_radius_assignment_and_dotted_refs() {
    let bad_constitutive = r#"
material Water {
    rho: 1000<kg/m³>,
    constitutive rho = 1<bogusUnit>
}
"#;
    assert!(contains(bad_constitutive, |kind| matches!(
        kind,
        DiagnosticKind::UnitNotParseable { unit } if unit == "bogusUnit"
    )));

    let bad_radius = r#"
domain Tank : Volume2D<m> [box: (0..1, 0..1)]
material Steel { rho: 7850<kg/m³> }
body Ball : RigidBody<Steel> {
    shape: Circle2D(radius: 0<cm>),
    pos: (0.5, 0.5)<m>
}
"#;
    assert!(contains(bad_radius, |kind| matches!(
        kind,
        DiagnosticKind::Dimensional { detail } if detail.contains("radius")
    )));

    let bad_lvalue = r#"
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell over Tank = 300<K>
law Bad over Tank {
    1<K> = T
}
"#;
    assert!(contains(bad_lvalue, |kind| matches!(
        kind,
        DiagnosticKind::Dimensional { detail } if detail.contains("assignment target")
    )));

    let bad_neg_pressure = r#"
domain Tank : Volume2D<m> [box: (0..1, 0..1)]
material Gel { rho: 1000<kg/m³> }
body Block : SoftBody<Gel> {
    shape: Box2D(size: (0.2, 0.2)<m>),
    pos: (0.5, 0.5)<m>,
    yield_stress: (-1)<Pa>
}
"#;
    let found = diagnostics(bad_neg_pressure);
    assert!(
        !found.iter().any(|d| matches!(
            &d.kind,
            DiagnosticKind::BindingDimension { binding, found, .. }
                if binding == "yield_stress" && *found == physis_core::Dimension::dimensionless()
        )),
        "(-1)<Pa> must keep Pa dimension: {found:#?}"
    );

    let dotted_guard = r#"
domain Tank : Volume2D<m> [box: (0..1, 0..1)]
material Water { T_ref: 293.15<K> }
field T : Scalar<K> @Cell over Tank = 300<K>
solve Run for 1<s> {
    refine Tank where T > Water.T_ref
}
"#;
    assert_eq!(diagnostics(dotted_guard), Vec::new());
}
