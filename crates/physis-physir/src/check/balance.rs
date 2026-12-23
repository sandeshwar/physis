//! Dimensional balance, frame and topological-form checks for declarations.

use physis_core::parse_unit;
use physis_syntax::ast::{Domain, DomainSet, Expr, Field, Law, Member, Stmt, TypeRef};

use crate::calculus::{Equation, Term, check_equation, check_forms, check_frames, divergence_form};
use crate::check::conservation::check_conservation;
use crate::check::world::{
    World, domain_names, error, expressions_identifiers, form_of, removed_names,
    statics_from_type_ref,
};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Checks a domain declaration.
pub(crate) fn check_domain(world: &World, domain: &Domain) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    if let Some(embedding) = &domain.embedded_in
        && !world.domains.contains(embedding)
    {
        diagnostics.push(error(
            &domain.name,
            DiagnosticKind::UndefinedReference {
                name: embedding.clone(),
            },
            format!("embedded in unknown domain `{embedding}`"),
        ));
    }
    let attribute_values: Vec<Expr> = domain
        .attributes
        .iter()
        .map(|attribute| attribute.value.clone())
        .collect();
    for name in expressions_identifiers(attribute_values.iter()) {
        if !is_known_parameter(world, &name) && !is_builtin_name(&name) {
            diagnostics.push(error(
                &domain.name,
                DiagnosticKind::UndefinedReference { name: name.clone() },
                format!("domain attribute references unknown parameter `{name}`"),
            ));
        }
    }
    diagnostics
}

/// Checks the declared type of one field.
pub(crate) fn check_field(world: &World, declaration: &str, field: &Field) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    if let Some(unit) = &field.ty.unit
        && parse_unit(&unit.text).is_err()
    {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::UnitNotParseable {
                unit: unit.text.clone(),
            },
            format!(
                "field `{}` has an unparseable unit `{}`",
                field.name, unit.text
            ),
        ));
    }
    let known_form =
        form_of(&field.ty.name).or_else(|| field.ty.marker.as_deref().and_then(form_of));
    if known_form.is_none() {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: format!(
                    "field `{}` has unknown topological type `{}`",
                    field.name, field.ty.name
                ),
            },
            format!(
                "field `{}` has unknown topological type `{}`",
                field.name, field.ty.name
            ),
        ));
    }
    if let Some(over) = &field.over
        && !world.is_spatial_entity(over)
        && over != "self"
    {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::UndefinedReference { name: over.clone() },
            format!(
                "field `{}` is declared over unknown domain `{over}`",
                field.name
            ),
        ));
    }
    diagnostics
}

/// Checks the member fields of a body or population.
pub(crate) fn check_body(
    world: &World,
    declaration: &str,
    members: &[Member],
) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    for member in members {
        if let Member::Field(field) = member {
            diagnostics.extend(check_field(world, declaration, field));
        }
    }
    diagnostics
}

/// Checks a law: parameter material names, the domain set, dimensional
/// balance, frames, operator forms and `conserves` claims.
pub(crate) fn check_law(world: &World, law: &Law) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    for param in &law.params {
        if !world.materials.contains(&param.ty.name) {
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::UndefinedReference {
                    name: param.ty.name.clone(),
                },
                format!(
                    "parameter `{}` names unknown material `{}`",
                    param.name, param.ty.name
                ),
            ));
        }
    }
    if let Some(over) = &law.over {
        check_domain_set(world, &law.name, over, &mut diagnostics);
        check_removed_fields(world, law, over, &mut diagnostics);
    }

    let mut scope = world.scope.for_law(law);
    let mut equations = Vec::new();
    for stmt in &law.body {
        match stmt {
            Stmt::Let { name, ty, value } => match scope.translate(value) {
                Ok(term) => {
                    if let Some(ty) = ty {
                        check_annotation(&law.name, name, ty, &term, &mut diagnostics);
                    }
                    for found in check_frames(&term) {
                        diagnostics.push(error(
                            &law.name,
                            DiagnosticKind::FrameViolation {
                                detail: found.message,
                            },
                            "frame error in a `let` binding",
                        ));
                    }
                    for found in check_forms(&term) {
                        diagnostics.push(error(
                            &law.name,
                            DiagnosticKind::TopologicalForm {
                                detail: found.message,
                            },
                            "inconsistent operator form in a `let` binding",
                        ));
                    }
                    scope.define(name.clone(), term.statics());
                }
                Err(found) => diagnostics.push(classify_translation(&law.name, found)),
            },
            Stmt::Equation { lhs, rhs } => match (scope.translate(lhs), scope.translate(rhs)) {
                (Ok(lhs), Ok(rhs)) => {
                    if lhs.dimension() != rhs.dimension() {
                        diagnostics.push(error(
                            &law.name,
                            DiagnosticKind::DimensionMismatch {
                                left: lhs.dimension(),
                                right: rhs.dimension(),
                            },
                            format!("equation `{lhs} == {rhs}` is dimensionally unbalanced"),
                        ));
                    }
                    push_frame_errors(&law.name, &lhs, &rhs, &mut diagnostics);
                    push_form_errors(&law.name, &lhs, "equation left side", &mut diagnostics);
                    push_form_errors(&law.name, &rhs, "equation right side", &mut diagnostics);
                    equations.push(Equation { lhs, rhs });
                }
                (Ok(_), Err(found)) | (Err(found), _) => {
                    diagnostics.push(classify_translation(&law.name, found));
                }
            },
            Stmt::Assign { .. } => {}
        }
    }
    check_conservation(law, &equations, &mut diagnostics);
    diagnostics
}

/// Checks a law's `over` and a couple's `on` domain sets.
pub(crate) fn check_domain_set(
    world: &World,
    declaration: &str,
    set: &DomainSet,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for name in domain_names(set) {
        if !world.is_spatial_entity(&name) {
            diagnostics.push(error(
                declaration,
                DiagnosticKind::UndefinedReference { name: name.clone() },
                format!("unknown domain or body `{name}` in a domain set"),
            ));
        }
    }
}

fn check_removed_fields(
    world: &World,
    law: &Law,
    over: &DomainSet,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let removed = removed_names(over);
    if removed.is_empty() {
        return;
    }
    let mut flagged = std::collections::BTreeSet::new();
    let mut references = Vec::new();
    for stmt in &law.body {
        match stmt {
            Stmt::Let { value, .. } => references.push(value),
            Stmt::Equation { lhs, rhs } => {
                references.push(lhs);
                references.push(rhs);
            }
            Stmt::Assign { target, value, .. } => {
                references.push(target);
                references.push(value);
            }
        }
    }
    for name in expressions_identifiers(references) {
        let Some(site) = world.field_site(&name) else {
            continue;
        };
        let Some(domain) = &site.domain else {
            continue;
        };
        if removed.contains(domain) && flagged.insert((name.clone(), domain.clone())) {
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::RemovedSetReference {
                    field: name.clone(),
                    domain: domain.clone(),
                },
                format!(
                    "law `{}` mentions field `{name}`, which is restricted to the removed set `{domain}`",
                    law.name
                ),
            ));
        }
    }
}

fn check_annotation(
    declaration: &str,
    name: &str,
    ty: &TypeRef,
    term: &Term,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let declared = match statics_from_type_ref(ty) {
        Ok(statics) => statics,
        Err(failure) => {
            diagnostics.push(error(
                declaration,
                failure.into_kind(),
                format!("`let {name}` has an unusable annotation"),
            ));
            return;
        }
    };
    if declared.dimension != term.dimension() {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::DimensionMismatch {
                left: declared.dimension,
                right: term.dimension(),
            },
            format!(
                "`let {name}` is declared with dimension `{}` but its value has `{}`",
                declared.dimension,
                term.dimension()
            ),
        ));
    }
    if declared.form != term.form() {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: format!(
                    "`let {name}` is declared as a {} but its value is a {}",
                    declared.form,
                    term.form()
                ),
            },
            format!(
                "`let {name}` is declared as a {} but its value is a {}",
                declared.form,
                term.form()
            ),
        ));
    }
}

fn push_frame_errors(
    declaration: &str,
    lhs: &Term,
    rhs: &Term,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for found in check_equation(lhs, rhs) {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::FrameViolation {
                detail: found.message,
            },
            "frame error in an equation",
        ));
    }
}

fn push_form_errors(
    declaration: &str,
    term: &Term,
    context: &str,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for found in check_forms(term) {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: found.message,
            },
            format!("inconsistent operator form on the {context}"),
        ));
    }
}

/// Classifies a diagnostic produced by expression translation.
pub(crate) fn classify_translation(declaration: &str, found: crate::Diagnostic) -> CheckDiagnostic {
    let message = found.message.clone();
    if message.contains("unknown identifier")
        || message.contains("is not a declared material or body")
        || message.contains("has no member")
        || message.contains("cannot be resolved")
    {
        let name = backticked(&message).unwrap_or_else(|| message.clone());
        error(
            declaration,
            DiagnosticKind::UndefinedReference { name },
            message,
        )
    } else if message.contains("unknown unit") {
        let unit = backticked(&message).unwrap_or_else(|| message.clone());
        error(
            declaration,
            DiagnosticKind::UnitNotParseable { unit },
            message,
        )
    } else if message.contains("not legal")
        || message.contains("topological form")
        || message.contains("cannot multiply a")
        || message.contains("is not defined")
        || message.contains("not part of the exterior-derivative chain")
    {
        error(
            declaration,
            DiagnosticKind::TopologicalForm {
                detail: message.clone(),
            },
            message,
        )
    } else {
        error(
            declaration,
            DiagnosticKind::Dimensional {
                detail: message.clone(),
            },
            message,
        )
    }
}

fn backticked(message: &str) -> Option<String> {
    let start = message.find('`')? + 1;
    let rest = message.get(start..)?;
    let end = rest.find('`')?;
    rest.get(..end).map(str::to_string)
}

fn is_known_parameter(world: &World, name: &str) -> bool {
    world.scope.symbol(name).is_some()
}

fn is_builtin_name(name: &str) -> bool {
    matches!(
        name,
        "grad"
            | "div"
            | "curl"
            | "dot"
            | "cross"
            | "abs"
            | "sqrt"
            | "transpose"
            | "min"
            | "max"
            | "exp"
            | "log"
            | "ln"
            | "sin"
            | "cos"
            | "tanh"
            | "atan"
            | "erf"
            | "dA"
            | "dV"
            | "dS"
            | "dl"
            | "dt"
    )
}

/// Re-exported for the conservation check: every divergence subterm of a law.
pub(crate) fn divergences(equations: &[Equation]) -> Vec<crate::calculus::DivergenceForm> {
    equations
        .iter()
        .flat_map(|equation| {
            let mut found = divergence_form(&equation.lhs);
            found.extend(divergence_form(&equation.rhs));
            found
        })
        .collect()
}

/// Re-exported for the conservation check: whether any subterm is a time
/// derivative.
pub(crate) fn has_time_derivative(term: &Term) -> bool {
    matches!(
        term.kind(),
        crate::calculus::TermKind::Partial { .. }
            | crate::calculus::TermKind::MaterialDerivative(_)
    ) || term.kind().children().into_iter().any(has_time_derivative)
}
