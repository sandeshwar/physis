//! Solve-block values at check time: horizon time, comparison guards,
//! `timestep: local_cfl(max_courant: …)` and known `gpu_auto` target
//! arguments. Unknown advisory settings are still accepted.

use physis_physir::check::{CheckDiagnostic, DiagnosticKind, check, diagnose};
use physis_syntax::parse;

fn items(source: &str) -> Vec<physis_syntax::Item> {
    parse(source).unwrap_or_else(|errors| panic!("snippet must parse: {errors:#?}"))
}

fn diagnostics(source: &str) -> Vec<CheckDiagnostic> {
    diagnose(&items(source))
}

fn solve_source(clause: &str) -> String {
    format!(
        r#"
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell over Tank = 300.0<K>
solve Droplet for 1.0<s> {{
    {clause}
}}
"#
    )
}

#[test]
fn a_time_horizon_checks_clean() {
    let source = solve_source("timestep : local_cfl(max_courant: 0.5)");
    assert_eq!(check(&items(&source)), Vec::new());

    let source = r#"
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell over Tank = 300.0<K>
solve Droplet for 2.0 * 1.0<s> { }
"#;
    assert_eq!(check(&items(source)), Vec::new());
}

#[test]
fn a_dimensioned_horizon_is_rejected() {
    let source = r#"
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell over Tank = 300.0<K>
solve Droplet for 1.0<m> { }
"#;
    let found = diagnostics(source);
    assert!(found.iter().any(|found| {
        found.declaration == "Droplet"
            && matches!(found.kind, DiagnosticKind::DimensionMismatch { .. })
            && found.diagnostic.message.contains("horizon")
    }));
}

#[test]
fn a_dimensionless_horizon_is_rejected() {
    let source = r#"
domain Tank : Volume2D<m>
field T : Scalar<K> @Cell over Tank = 300.0<K>
solve Droplet for 1.0 { }
"#;
    let found = diagnostics(source);
    assert!(
        found
            .iter()
            .any(|found| matches!(found.kind, DiagnosticKind::DimensionMismatch { .. }))
    );
}

#[test]
fn a_valid_gpu_auto_target_checks_clean() {
    for clause in [
        "target : gpu_auto(precision: f32)",
        "target : gpu_auto(precision: mixed_f32_f64, tolerance: 1e-4)",
    ] {
        let source = solve_source(clause);
        assert_eq!(check(&items(&source)), Vec::new(), "{clause}");
    }
}

#[test]
fn a_dimensioned_gpu_auto_argument_is_rejected() {
    for clause in [
        "target : gpu_auto(tolerance: 1e-4<s>)",
        "target : gpu_auto(precision: 1.0<m>)",
    ] {
        let source = solve_source(clause);
        let found = diagnostics(&source);
        assert!(
            found.iter().any(|found| found.declaration == "Droplet"
                && matches!(found.kind, DiagnosticKind::DimensionMismatch { .. })),
            "{clause} must be rejected: {found:#?}"
        );
    }
}

#[test]
fn a_sleep_guard_must_be_a_dimensionless_comparison() {
    let dimensioned = solve_source("sleep : where T");
    let found = diagnostics(&dimensioned);
    assert!(
        found
            .iter()
            .any(|found| matches!(found.kind, DiagnosticKind::DimensionMismatch { .. }))
    );

    let not_a_comparison = solve_source("sleep : where 1");
    let found = diagnostics(&not_a_comparison);
    assert!(found.iter().any(|found| matches!(
        found.kind,
        DiagnosticKind::InvalidSolveSetting { ref setting } if setting == "sleep"
    )));
}

#[test]
fn a_valid_local_cfl_timestep_checks_clean() {
    let source = solve_source("timestep : local_cfl(max_courant: 0.5)");
    assert_eq!(check(&items(&source)), Vec::new());
}

#[test]
fn an_unknown_advisory_setting_checks_clean() {
    let source = solve_source("mystery_setting : 0.5");
    assert_eq!(check(&items(&source)), Vec::new());
}

#[test]
fn a_dimensioned_max_courant_is_rejected() {
    let source = solve_source("timestep : local_cfl(max_courant: 0.5<m>)");
    let found = diagnostics(&source);
    assert!(found.iter().any(|found| matches!(
        found.kind,
        DiagnosticKind::DimensionMismatch { .. }
    ) && found.declaration == "Droplet"));
}

#[test]
fn a_literal_max_courant_must_be_positive_and_at_most_one() {
    for value in ["0.0", "-0.5", "1.5"] {
        let source = solve_source(&format!("timestep : local_cfl(max_courant: {value})"));
        let found = diagnostics(&source);
        assert!(
            found
                .iter()
                .any(|found| matches!(found.kind, DiagnosticKind::Dimensional { .. })),
            "`max_courant: {value}` must be rejected"
        );
    }
}

#[test]
fn an_unknown_timestep_method_names_local_cfl() {
    let source = solve_source("timestep : rk4(0.5)");
    let found = diagnostics(&source);
    let diagnostic = found
        .iter()
        .find(|found| matches!(found.kind, DiagnosticKind::UnknownTimestepMethod { .. }))
        .expect("rk4 is an unknown timestep method");
    assert_eq!(diagnostic.declaration, "Droplet");
    assert!(diagnostic.diagnostic.message.contains("rk4"));
    assert!(diagnostic.diagnostic.message.contains("local_cfl"));
}

#[test]
fn a_sleep_guard_is_checked() {
    let source = solve_source("sleep : where |∂T/∂t| < 1<m>");
    let found = diagnostics(&source);
    assert!(
        found
            .iter()
            .any(|found| matches!(found.kind, DiagnosticKind::DimensionMismatch { .. }))
    );

    let not_a_guard = solve_source("sleep : 0.5");
    let found = diagnostics(&not_a_guard);
    assert!(found.iter().any(|found| matches!(
        found.kind,
        DiagnosticKind::InvalidSolveSetting { ref setting } if setting == "sleep"
    )));
}
