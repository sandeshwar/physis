//! Interface and strategy checks: `couple` blocks, `solve` targets and
//! attribute-driven parameters.

use physis_core::{Base, Dimension, parse_unit};
use physis_syntax::Span;
use physis_syntax::ast::{
    Argument, BinOp, Couple, DomainSet, Expr, ExprKind, Law, Solve, SolveClause, Stmt, StringPart,
    TypeRef, UnaryOp,
};
use std::collections::BTreeSet;

use crate::calculus::{Form, Scope, Statics, Term, check_forms, check_frames};
use crate::check::balance::{check_assignment, check_domain_set, classify_translation};
use crate::check::bindings::si_magnitude;
use crate::check::conservation::{ConservedFlux, conserved_fluxes, term_symbols};
use crate::check::world::{
    World, domain_names, dotted_name, error, expressions_identifiers, removed_names,
    restricted_variables, statics_from_type_ref, value_references,
};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Anchors a diagnostic at the expression that provoked it.
fn anchored(mut diagnostic: CheckDiagnostic, span: Span) -> CheckDiagnostic {
    diagnostic.fill_span(span);
    diagnostic
}

/// Checks a `couple` block: declared boundary variables and dimensional
/// agreement across the shared boundary.
pub(crate) fn check_couple(world: &World, couple: &Couple) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    check_domain_set(world, &couple.name, &couple.on, &mut diagnostics);
    check_interface_surface(couple, &mut diagnostics);
    check_interface_entities(world, couple, &mut diagnostics);
    let conservation_laws = coupled_conservation_laws(world, couple);
    let mut scope = world.scope.clone();
    for (name, statics) in &world.law_locals {
        scope.define_local(name.clone(), *statics);
    }
    for stmt in &couple.body {
        let before = diagnostics.len();
        match stmt {
            Stmt::Let {
                name, ty, value, ..
            } => match scope.translate(value) {
                Ok(term) => {
                    if let Some(ty) = ty {
                        check_couple_annotation(&couple.name, name, ty, &term, &mut diagnostics);
                    }
                    for found in check_frames(&term) {
                        diagnostics.push(error(
                            &couple.name,
                            DiagnosticKind::FrameViolation {
                                detail: found.message,
                            },
                            "frame error in a `let` binding",
                        ));
                    }
                    for found in check_forms(&term) {
                        diagnostics.push(error(
                            &couple.name,
                            DiagnosticKind::TopologicalForm {
                                detail: found.message,
                            },
                            "inconsistent operator form in a `let` binding",
                        ));
                    }
                    scope.define_local(name.clone(), term.statics());
                }
                Err(found) => diagnostics.push(classify_translation(&couple.name, found)),
            },
            Stmt::Equation { lhs, rhs, .. } => {
                for base in restricted_variables([lhs, rhs]) {
                    check_boundary_variable(&scope, &couple.name, base, &mut diagnostics);
                }
                let left = scope.translate(lhs);
                let right = scope.translate(rhs);
                // The `flux(...)` operator itself is still opaque to the
                // dimension checker, so the unsupported-function error for the
                // call is skipped. Every identifier in the equation — the
                // `flux(...)` argument and the permeability and concentrations
                // it relates — must be declared; undeclared names are reported.
                let opaque_flux = contains_flux_call(lhs) || contains_flux_call(rhs);
                for result in [&left, &right] {
                    if let Err(found) = result {
                        let classified = classify_translation(&couple.name, found.clone());
                        let skip = opaque_flux
                            && (found.message.contains("unsupported function `flux`")
                                || classified
                                    .diagnostic
                                    .message
                                    .contains("unsupported function `flux`")
                                // `permeability` is the documented optional wall
                                // parameter: omitting its declaration means the
                                // fixed-concentration p -> infinity limit, so
                                // it is not an undefined name here. Every other
                                // identifier in the flux equation must resolve.
                                || matches!(
                                    &classified.kind,
                                    DiagnosticKind::UndefinedReference { name }
                                        if name == "permeability"
                                ));
                        if !skip {
                            diagnostics.push(classified);
                        }
                    }
                }
                if let (Ok(left), Ok(right)) = (&left, &right)
                    && left.dimension() != right.dimension()
                {
                    diagnostics.push(error(
                        &couple.name,
                        DiagnosticKind::CoupleDimensionMismatch {
                            left: left.dimension(),
                            right: right.dimension(),
                        },
                        format!(
                            "the two sides of the boundary condition carry `{}` and `{}`",
                            left.dimension(),
                            right.dimension()
                        ),
                    ));
                }
                for (term, context) in [
                    (left.as_ref().ok(), "boundary condition left side"),
                    (right.as_ref().ok(), "boundary condition right side"),
                ] {
                    if let Some(term) = term {
                        for found in check_frames(term) {
                            if !found.message.contains("mixes Eulerian and Lagrangian") {
                                diagnostics.push(error(
                                    &couple.name,
                                    DiagnosticKind::FrameViolation {
                                        detail: found.message,
                                    },
                                    format!("frame error on the {context}"),
                                ));
                            }
                        }
                        for found in check_forms(term) {
                            diagnostics.push(error(
                                &couple.name,
                                DiagnosticKind::TopologicalForm {
                                    detail: found.message,
                                },
                                format!("inconsistent operator form on the {context}"),
                            ));
                        }
                    }
                }
                check_flux_continuity(
                    &couple.name,
                    &couple.surface,
                    lhs,
                    rhs,
                    left.as_ref().ok(),
                    right.as_ref().ok(),
                    &mut diagnostics,
                );
                if is_flux_continuity(lhs, rhs, left.as_ref().ok(), right.as_ref().ok()) {
                    for (expr, term) in [(lhs, left.as_ref().ok()), (rhs, right.as_ref().ok())] {
                        if is_flux_expression(expr, term)
                            && let Some(term) = term
                        {
                            check_flux_against_laws(
                                &couple.name,
                                &couple.surface,
                                world,
                                &conservation_laws,
                                term,
                                &mut diagnostics,
                            );
                        }
                    }
                }
            }
            Stmt::Assign { target, value, .. } => {
                diagnostics.extend(check_assignment(&couple.name, &scope, target, value, true));
            }
        }
        for diagnostic in &mut diagnostics[before..] {
            diagnostic.fill_span(stmt.span());
        }
    }
    diagnostics
}

/// Requires the `on` set to be a boundary rather than a volume set.
fn check_interface_surface(couple: &Couple, diagnostics: &mut Vec<CheckDiagnostic>) {
    if matches!(couple.on, DomainSet::Boundary(_)) {
        return;
    }
    diagnostics.push(error(
        &couple.name,
        DiagnosticKind::CoupleSurfaceNotBoundary {
            surface: couple.surface.clone(),
        },
        format!(
            "interface surface `{}` is not the boundary of a coupled domain or body; declare it as `∂(A ∩ B)`",
            couple.surface
        ),
    ));
}

/// Checks that the surface really bounds the coupled set: the entities named in
/// `on` must be referenced by the couple body, and every domain or body the
/// body references must appear in `on`. Also rejects a boundary intersection
/// such as `∂(A ∩ A)` that names the same entity twice.
fn check_interface_entities(
    world: &World,
    couple: &Couple,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let DomainSet::Boundary(inner) = &couple.on else {
        return;
    };
    let mut repeated = BTreeSet::new();
    collect_self_intersections(inner, &mut repeated);
    for entity in repeated {
        diagnostics.push(error(
            &couple.name,
            DiagnosticKind::CoupleSurfaceSelfIntersection {
                entity: entity.clone(),
            },
            format!(
                "the interface surface `{}` intersects `{entity}` with itself; name two distinct declared domains or bodies",
                couple.surface
            ),
        ));
    }

    let surface = domain_names(&couple.on);
    let coupled = coupled_entities(world, couple);
    for entity in &surface {
        if !coupled.contains(entity) {
            diagnostics.push(error(
                &couple.name,
                DiagnosticKind::CoupleSurfaceUnrelatedEntity {
                    entity: entity.clone(),
                },
                format!(
                    "the interface surface `{}` names `{entity}`, but the couple body never references it; the surface must bound the coupled domains or bodies",
                    couple.surface
                ),
            ));
        }
    }
    for entity in &coupled {
        if !surface.contains(entity) {
            diagnostics.push(error(
                &couple.name,
                DiagnosticKind::CoupleSurfaceMissingEntity {
                    entity: entity.clone(),
                },
                format!(
                    "the couple body references `{entity}`, but the interface surface `{}` does not name it; declare the boundary of the coupled set as `∂(… ∩ {entity})`",
                    couple.surface
                ),
            ));
        }
    }
}

/// Every entity named more than once across the two sides of an intersection
/// inside the boundary set.
fn collect_self_intersections(set: &DomainSet, repeated: &mut BTreeSet<String>) {
    match set {
        DomainSet::Name(_) => {}
        DomainSet::Inter(lhs, rhs) => {
            let left = domain_names(lhs);
            let right = domain_names(rhs);
            for name in left.intersection(&right) {
                repeated.insert(name.clone());
            }
            collect_self_intersections(lhs, repeated);
            collect_self_intersections(rhs, repeated);
        }
        DomainSet::Union(lhs, rhs) | DomainSet::Diff(lhs, rhs) => {
            collect_self_intersections(lhs, repeated);
            collect_self_intersections(rhs, repeated);
        }
        DomainSet::Boundary(inner) => collect_self_intersections(inner, repeated),
    }
}

/// The declared domains and bodies the couple body actually references, either
/// directly or through a field restricted to them.
fn coupled_entities(world: &World, couple: &Couple) -> BTreeSet<String> {
    let mut expressions = Vec::new();
    for stmt in &couple.body {
        match stmt {
            Stmt::Let { value, .. } => expressions.push(value),
            Stmt::Equation { lhs, rhs, .. } => {
                expressions.push(lhs);
                expressions.push(rhs);
            }
            Stmt::Assign { target, value, .. } => {
                expressions.push(target);
                expressions.push(value);
            }
        }
    }
    let mut entities = BTreeSet::new();
    for name in expressions_identifiers(expressions) {
        if world.is_spatial_entity(&name) {
            entities.insert(name.clone());
        }
        if let Some(domain) = world
            .field_site(&name)
            .and_then(|site| site.domain.as_ref())
        {
            entities.insert(domain.clone());
        }
    }
    entities
}

/// Checks a `let` annotation in a couple, giving traction bindings their
/// force-per-area (Traction) rules.
fn check_couple_annotation(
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
    if is_traction(name, &declared) {
        check_traction(declaration, name, declared, term, diagnostics);
        return;
    }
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

fn is_traction(name: &str, declared: &Statics) -> bool {
    name.eq_ignore_ascii_case("traction")
        || (declared.form == Form::Edge && declared.dimension == pressure())
}

fn check_traction(
    declaration: &str,
    name: &str,
    declared: Statics,
    term: &Term,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let expected = pressure();
    if declared.dimension != expected {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::CoupleTractionMismatch {
                expected,
                found: declared.dimension,
            },
            format!(
                "`let {name}` declares a traction with dimension `{}`; a traction must be a force per area (`Pa`)",
                declared.dimension
            ),
        ));
    } else if term.dimension() != expected {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::CoupleTractionMismatch {
                expected,
                found: term.dimension(),
            },
            format!(
                "`let {name}` has dimension `{}` but a traction must be a force per area (`Pa`)",
                term.dimension()
            ),
        ));
    }
    if declared.form != Form::Edge {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::CoupleTractionFormMismatch {
                found: declared.form,
            },
            format!(
                "`let {name}` has surface type `{}`; a traction must be a vector (`Vector<Pa>`)",
                declared.form
            ),
        ));
    } else if term.form() != Form::Edge {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::CoupleTractionFormMismatch { found: term.form() },
            format!(
                "`let {name}` has surface type `{}`; a traction must be a vector (`Vector<Pa>`)",
                term.form()
            ),
        ));
    }
}

/// Whether an equation is a flux-continuity statement: either side is written
/// as a flux or carries the face form.
fn is_flux_continuity(lhs: &Expr, rhs: &Expr, left: Option<&Term>, right: Option<&Term>) -> bool {
    is_flux_expression(lhs, left) || is_flux_expression(rhs, right)
}

/// Whether one side of a flux-continuity equation is a flux.
fn is_flux_expression(expr: &Expr, term: Option<&Term>) -> bool {
    contains_flux_marker(expr) || term.is_some_and(|term| term.form() == Form::Face)
}

/// Recognises a flux-continuity equation and checks that both sides carry the
/// same form and the same orientation sign.
fn check_flux_continuity(
    declaration: &str,
    surface: &str,
    lhs: &Expr,
    rhs: &Expr,
    left: Option<&Term>,
    right: Option<&Term>,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if !is_flux_continuity(lhs, rhs, left, right) {
        return;
    }
    if let (Some(left_negated), Some(right_negated)) =
        (explicit_negation(lhs), explicit_negation(rhs))
        && left_negated != right_negated
    {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::CoupleFluxSignMismatch {
                left_negated,
                right_negated,
            },
            format!(
                "the flux across `{surface}` is discontinuous: the two sides carry opposite signs; use one outward-normal orientation on both sides"
            ),
        ));
    }
    if let (Some(left), Some(right)) = (left, right)
        && left.form() != right.form()
    {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::CoupleFluxFormMismatch {
                left: left.form(),
                right: right.form(),
            },
            format!(
                "the flux across `{surface}` has mismatched forms `{}` and `{}`; both sides must carry the same form",
                left.form(),
                right.form()
            ),
        ));
    }
}

/// A conserving law that applies to one of the couple's coupled entities.
struct CoupledLaw<'a> {
    law: &'a Law,
    /// Domains and bodies the law is over, after removing `\` operands.
    entities: BTreeSet<String>,
    /// The conserved fluxes the law declares.
    fluxes: Vec<ConservedFlux>,
}

/// Every conserving law whose domain set overlaps the couple's coupled
/// entities.
fn coupled_conservation_laws<'a>(world: &'a World, couple: &Couple) -> Vec<CoupledLaw<'a>> {
    let coupled = domain_names(&couple.on);
    world
        .law_decls
        .iter()
        .filter_map(|law| {
            if law.conserves.is_empty() {
                return None;
            }
            let entities = law_entities(law);
            if !entities.is_empty() && entities.is_disjoint(&coupled) {
                return None;
            }
            let fluxes = conserved_fluxes(&world.scope, law);
            if fluxes.is_empty() {
                return None;
            }
            Some(CoupledLaw {
                law,
                entities,
                fluxes,
            })
        })
        .collect()
}

/// The entities a law is over: the names in its `over` set minus the removed
/// operands of `\`.
fn law_entities(law: &Law) -> BTreeSet<String> {
    let Some(over) = &law.over else {
        return BTreeSet::new();
    };
    let mut entities = domain_names(over);
    for removed in removed_names(over) {
        entities.remove(&removed);
    }
    entities
}

/// Cross-checks one flux side of a couple against the conserving laws on the
/// side's domain: the flux dimension must match one of their conserved flux
/// dimensions, and the symbols it uses must be the symbols of that divergence.
fn check_flux_against_laws(
    declaration: &str,
    surface: &str,
    world: &World,
    laws: &[CoupledLaw<'_>],
    term: &Term,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if laws.is_empty() {
        return;
    }
    let symbols = term_symbols(term);
    let side_entities: BTreeSet<String> = symbols
        .iter()
        .filter_map(|name| world.fields.get(name))
        .filter_map(|site| site.domain.clone())
        .collect();
    let relevant: Vec<&CoupledLaw<'_>> = laws
        .iter()
        .filter(|law| {
            side_entities.is_empty()
                || law.entities.is_empty()
                || !law.entities.is_disjoint(&side_entities)
        })
        .collect();
    if relevant.is_empty() {
        return;
    }

    let found_dimension = term.dimension();
    let mut matching = Vec::new();
    for law in &relevant {
        for flux in &law.fluxes {
            if flux.dimension == found_dimension {
                matching.push((*law, flux));
            }
        }
    }
    if matching.is_empty() {
        if let Some(law) = relevant.first()
            && let Some(flux) = law.fluxes.first()
        {
            diagnostics.push(error(
                declaration,
                DiagnosticKind::CoupleFluxMismatch {
                    quantity: flux.quantity.clone(),
                    law: law.law.name.clone(),
                    expected: flux.dimension,
                    found: found_dimension,
                },
                format!(
                    "the boundary flux across `{surface}` carries `{found_dimension}`, but `conserves {}` in law `{}` declares a flux of `{}`",
                    flux.quantity, law.law.name, flux.dimension
                ),
            ));
        }
        return;
    }

    let found_symbols = flux_symbols(world, &symbols);
    let mut fallback = None;
    for (law, flux) in &matching {
        let expected = flux_symbols(world, &flux.symbols);
        if expected.is_empty() || found_symbols.is_subset(&expected) {
            return;
        }
        if fallback.is_none() {
            fallback = Some((*law, *flux, expected));
        }
    }
    if let Some((law, flux, expected)) = fallback {
        let expected = display_symbols(&expected);
        let found = display_symbols(&found_symbols);
        diagnostics.push(error(
            declaration,
            DiagnosticKind::CoupleFluxSymbolMismatch {
                quantity: flux.quantity.clone(),
                law: law.law.name.clone(),
                expected: expected.clone(),
                found: found.clone(),
            },
            format!(
                "the boundary flux across `{surface}` uses `{found}`, but `conserves {}` in law `{}` uses `{expected}` in its divergence",
                flux.quantity, law.law.name
            ),
        ));
    }
}

/// The known constitutive symbols of a flux expression: declared fields,
/// material bindings and law locals, with scope builtins removed and
/// qualified body fields reduced to the field name the law uses. Couple-local
/// `let` aliases are opaque and are not compared.
fn flux_symbols(world: &World, symbols: &BTreeSet<String>) -> BTreeSet<String> {
    symbols
        .iter()
        .filter(|name| is_constitutive_symbol(world, name))
        .map(|name| {
            if world
                .fields
                .get(name)
                .is_some_and(|site| site.domain.is_some())
                && let Some((_, field)) = name.rsplit_once('.')
            {
                field.to_string()
            } else {
                name.clone()
            }
        })
        .collect()
}

fn is_constitutive_symbol(world: &World, name: &str) -> bool {
    if world.fields.contains_key(name) || world.law_locals.contains_key(name) {
        return true;
    }
    name.rsplit_once('.')
        .is_some_and(|(owner, _)| world.materials.contains(owner))
}

fn display_symbols(symbols: &BTreeSet<String>) -> String {
    symbols.iter().cloned().collect::<Vec<_>>().join(", ")
}

fn contains_flux_call(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            matches!(&callee.kind, ExprKind::Ident(name) if name == "flux")
                || contains_flux_call(callee)
                || args.iter().any(|arg| match arg {
                    Argument::Positional(expr) | Argument::Named { value: expr, .. } => {
                        contains_flux_call(expr)
                    }
                })
        }
        ExprKind::Member { base, .. }
        | ExprKind::Unary { expr: base, .. }
        | ExprKind::Grad(base)
        | ExprKind::Divergence(base)
        | ExprKind::Curl(base)
        | ExprKind::MaterialDerivative(base)
        | ExprKind::FrameConversion { expr: base, .. }
        | ExprKind::Abs(base)
        | ExprKind::Where(base)
        | ExprKind::Restrict { base, .. }
        | ExprKind::Partial { expr: base, .. }
        | ExprKind::Quantity { value: base, .. } => contains_flux_call(base),
        ExprKind::Index { base, index } => contains_flux_call(base) || contains_flux_call(index),
        ExprKind::Binary { lhs, rhs, .. } => contains_flux_call(lhs) || contains_flux_call(rhs),
        ExprKind::Tuple(items) => items.iter().any(contains_flux_call),
        ExprKind::Integral { integrand, .. } => contains_flux_call(integrand),
        ExprKind::InterpolatedString(parts) => parts.iter().any(|part| match part {
            StringPart::Expr(expr) => contains_flux_call(expr),
            StringPart::Literal(_) => false,
        }),
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::GradOp => false,
    }
}

/// Whether an expression is written as a flux: a `flux(…)` call or a normal
/// component `… · n_out`.
fn contains_flux_marker(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Call { callee, args } => {
            matches!(&callee.kind, ExprKind::Ident(name) if name == "flux")
                || contains_flux_marker(callee)
                || args.iter().any(|arg| match arg {
                    Argument::Positional(expr) | Argument::Named { value: expr, .. } => {
                        contains_flux_marker(expr)
                    }
                })
        }
        ExprKind::Ident(name) => name == "n_out",
        ExprKind::Member { base, .. }
        | ExprKind::Unary { expr: base, .. }
        | ExprKind::Grad(base)
        | ExprKind::Divergence(base)
        | ExprKind::Curl(base)
        | ExprKind::MaterialDerivative(base)
        | ExprKind::FrameConversion { expr: base, .. }
        | ExprKind::Abs(base)
        | ExprKind::Where(base)
        | ExprKind::Restrict { base, .. }
        | ExprKind::Partial { expr: base, .. }
        | ExprKind::Quantity { value: base, .. } => contains_flux_marker(base),
        ExprKind::Index { base, index } => {
            contains_flux_marker(base) || contains_flux_marker(index)
        }
        ExprKind::Binary { lhs, rhs, .. } => contains_flux_marker(lhs) || contains_flux_marker(rhs),
        ExprKind::Tuple(items) => items.iter().any(contains_flux_marker),
        ExprKind::Integral { integrand, .. } => contains_flux_marker(integrand),
        ExprKind::InterpolatedString(parts) => parts.iter().any(|part| match part {
            StringPart::Expr(expr) => contains_flux_marker(expr),
            StringPart::Literal(_) => false,
        }),
        ExprKind::Number(_) | ExprKind::Bool(_) | ExprKind::String(_) | ExprKind::GradOp => false,
    }
}

/// The explicit orientation sign of an expression: `Some(true)` when it is
/// written negated, `Some(false)` when not, and `None` when additive terms
/// disagree and the sign cannot be read from syntax.
fn explicit_negation(expr: &Expr) -> Option<bool> {
    match &expr.kind {
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => explicit_negation(inner).map(|negated| !negated),
        ExprKind::Unary {
            op: UnaryOp::Pos | UnaryOp::Not,
            expr: inner,
        } => explicit_negation(inner),
        ExprKind::Binary {
            op: BinOp::Mul | BinOp::Div | BinOp::Dot | BinOp::Cross,
            lhs,
            rhs,
        } => Some(explicit_negation(lhs)? ^ explicit_negation(rhs)?),
        ExprKind::Binary {
            op: BinOp::Add,
            lhs,
            rhs,
        } => {
            let left = explicit_negation(lhs)?;
            let right = explicit_negation(rhs)?;
            (left == right).then_some(left)
        }
        ExprKind::Binary {
            op: BinOp::Sub,
            lhs,
            rhs,
        } => {
            let left = explicit_negation(lhs)?;
            let right = !explicit_negation(rhs)?;
            (left == right).then_some(left)
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            Some(explicit_negation(lhs)? ^ explicit_negation(rhs)?)
        }
        ExprKind::Call { callee, args } => {
            let mut negated = explicit_negation(callee)?;
            for arg in args {
                let expr = match arg {
                    Argument::Positional(expr) | Argument::Named { value: expr, .. } => expr,
                };
                negated ^= explicit_negation(expr)?;
            }
            Some(negated)
        }
        ExprKind::Tuple(items) => {
            let mut negated = false;
            for item in items {
                negated ^= explicit_negation(item)?;
            }
            Some(negated)
        }
        ExprKind::Member { base, .. }
        | ExprKind::Index { base, .. }
        | ExprKind::Grad(base)
        | ExprKind::Divergence(base)
        | ExprKind::Curl(base)
        | ExprKind::MaterialDerivative(base)
        | ExprKind::FrameConversion { expr: base, .. }
        | ExprKind::Abs(base)
        | ExprKind::Where(base)
        | ExprKind::Restrict { base, .. }
        | ExprKind::Partial { expr: base, .. }
        | ExprKind::Quantity { value: base, .. } => explicit_negation(base),
        ExprKind::Integral { integrand, .. } => explicit_negation(integrand),
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::InterpolatedString(_)
        | ExprKind::GradOp => Some(false),
    }
}

fn pressure() -> Dimension {
    *parse_unit("Pa").expect("Pa is a valid unit").dimension()
}

/// Checks a `solve` block: the horizon, refinement and surrogate targets,
/// guard dimensions, and the recognised settings (`timestep`, `max_dt`, `sleep` and
/// `target`).
pub(crate) fn check_solve(world: &World, solve: &Solve) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    check_time(
        world,
        &solve.name,
        "the solve horizon",
        &solve.horizon,
        &mut diagnostics,
    );
    for clause in &solve.clauses {
        match clause {
            SolveClause::Refine { target, condition } => {
                if !world.is_spatial_entity(target) {
                    diagnostics.push(error(
                        &solve.name,
                        DiagnosticKind::UndefinedReference {
                            name: target.clone(),
                        },
                        format!("refinement target `{target}` is not a declared domain or body"),
                    ));
                }
                check_guard(world, &solve.name, "refine", condition, &mut diagnostics);
            }
            SolveClause::Surrogate { target, via } => {
                if !world.laws.contains(target) && !world.reactions.contains(target) {
                    diagnostics.push(error(
                        &solve.name,
                        DiagnosticKind::UndefinedReference {
                            name: target.clone(),
                        },
                        format!("surrogate target `{target}` is not a declared law or reaction"),
                    ));
                }
                check_surrogate(world, &solve.name, via, &mut diagnostics);
            }
            SolveClause::Setting { name, value } => {
                match name.as_str() {
                    "timestep" => check_timestep(world, &solve.name, value, &mut diagnostics),
                    "max_dt" => check_step(world, &solve.name, "max_dt", value, &mut diagnostics),
                    "integrator" if !matches!(&value.kind, ExprKind::Ident(id) if matches!(id.as_str(), "auto" | "imex" | "newton" | "global_newton" | "explicit")) =>
                    {
                        diagnostics.push(anchored(
                            error(
                                &solve.name,
                                DiagnosticKind::InvalidSolveSetting {
                                    setting: name.clone(),
                                },
                                "`integrator` expects `explicit`, `imex`, `newton`, `global_newton` or `auto`",
                            ),
                            value.span,
                        ));
                    }
                    "diffusion_scheme"
                        if !matches!(&value.kind, ExprKind::Ident(id)
                    if matches!(id.as_str(), "second_order" | "limited_fourth_order")) =>
                    {
                        diagnostics.push(anchored(
                        error(
                            &solve.name,
                            DiagnosticKind::InvalidSolveSetting { setting: name.clone() },
                            "`diffusion_scheme` expects `second_order` or `limited_fourth_order`",
                        ),
                        value.span,
                    ));
                    }
                    "sleep" => check_sleep(world, &solve.name, value, &mut diagnostics),
                    "target" => check_target(world, &solve.name, value, &mut diagnostics),
                    _ => {}
                }
            }
        }
    }
    diagnostics
}

/// Checks a duration shared by the solve horizon and step limits.
fn check_time(
    world: &World,
    declaration: &str,
    label: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match world.scope.translate(value) {
        Ok(term) => {
            let time = Dimension::base(Base::Time);
            if term.dimension() != time {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::DimensionMismatch {
                            left: term.dimension(),
                            right: time,
                        },
                        format!(
                            "{label} must be a time in seconds, found `{}`",
                            term.dimension()
                        ),
                    ),
                    value.span,
                ));
            } else if term.form() != Form::Point {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::TopologicalForm {
                            detail: format!("{label} must be a scalar time"),
                        },
                        format!("{label} must be a scalar time, found `{}`", term.form()),
                    ),
                    value.span,
                ));
            }
        }
        Err(found) => {
            if !found.message.contains("unknown unit") {
                diagnostics.push(classify_translation(declaration, found));
            }
        }
    }
}

/// Step sizes must be positive even when the horizon is allowed to be zero.
fn check_step(
    world: &World,
    declaration: &str,
    name: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let before = diagnostics.len();
    check_time(world, declaration, &format!("`{name}`"), value, diagnostics);
    if before == diagnostics.len()
        && let Some(dt) = si_magnitude(value)
        && !(dt.is_finite() && dt > 0.0)
    {
        diagnostics.push(anchored(
            error(
                declaration,
                DiagnosticKind::InvalidSolveSetting {
                    setting: name.to_string(),
                },
                format!("`{name}` must be a positive finite time"),
            ),
            value.span,
        ));
    }
}

/// Checks the two time integration settings, `local_cfl` and `fixed`.
fn check_timestep(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let ExprKind::Call { callee, args } = &value.kind else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "timestep".to_string(),
            },
            "`timestep` must call `local_cfl(max_courant: …)` or `fixed(dt: …)`",
        ));
        return;
    };
    let ExprKind::Ident(method) = &callee.kind else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "timestep".to_string(),
            },
            "`timestep` must call a named method; supported methods are `local_cfl` and `fixed`",
        ));
        return;
    };
    if method == "fixed" {
        if let [Argument::Named { name, value }] = args.as_slice()
            && name == "dt"
        {
            check_step(world, declaration, "dt", value, diagnostics);
        } else {
            diagnostics.push(anchored(
                error(
                    declaration,
                    DiagnosticKind::InvalidSolveSetting {
                        setting: "timestep".to_string(),
                    },
                    "`fixed` takes a single named `dt` argument, e.g. `fixed(dt: 1<ms>)`",
                ),
                value.span,
            ));
        }
        return;
    }
    if method != "local_cfl" {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::UnknownTimestepMethod {
                name: method.clone(),
            },
            format!(
                "unknown timestep method `{method}`; supported methods are `local_cfl` and `fixed`"
            ),
        ));
        return;
    }

    let mut max_courant: Option<&Expr> = None;
    for argument in args {
        match argument {
            Argument::Named { name, value } if name == "max_courant" => {
                if max_courant.replace(value).is_some() {
                    diagnostics.push(error(
                        declaration,
                        DiagnosticKind::InvalidSolveSetting {
                            setting: "timestep".to_string(),
                        },
                        "`local_cfl` takes a single `max_courant` argument",
                    ));
                }
            }
            Argument::Named { name, .. } => {
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::InvalidSolveSetting {
                        setting: "timestep".to_string(),
                    },
                    format!(
                        "`local_cfl` argument `{name}` is not supported; only `max_courant` is recognised"
                    ),
                ));
            }
            Argument::Positional(_) => {
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::InvalidSolveSetting {
                        setting: "timestep".to_string(),
                    },
                    "`local_cfl` takes only the named `max_courant` argument",
                ));
            }
        }
    }
    let Some(max_courant) = max_courant else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "timestep".to_string(),
            },
            "`local_cfl` needs a `max_courant` argument",
        ));
        return;
    };
    check_courant(world, declaration, max_courant, diagnostics);
}

/// Checks that a `max_courant` value is a dimensionless scalar and, when it is
/// a literal, lies in `(0, 1]`.
fn check_courant(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match world.scope.translate(value) {
        Ok(term) => {
            if term.dimension() != Dimension::dimensionless() {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::DimensionMismatch {
                            left: term.dimension(),
                            right: Dimension::dimensionless(),
                        },
                        format!(
                            "`max_courant` must be dimensionless, found `{}`",
                            term.dimension()
                        ),
                    ),
                    value.span,
                ));
                return;
            }
            if term.form() != Form::Point {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::TopologicalForm {
                            detail: "`max_courant` must be a scalar".to_string(),
                        },
                        format!("`max_courant` must be a scalar, found `{}`", term.form()),
                    ),
                    value.span,
                ));
                return;
            }
            if let Some(number) = literal_number(value)
                && !(number.is_finite() && number > 0.0 && number <= 1.0)
            {
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::Dimensional {
                        detail: format!("`max_courant` must be in `(0, 1]`, found {number}"),
                    },
                    format!("`max_courant` must be a positive number at most 1, found {number}"),
                ));
            }
        }
        Err(found) => diagnostics.push(classify_translation(declaration, found)),
    }
}

/// A numeric literal, including a dimensionless unit literal or a signed one.
fn literal_number(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        ExprKind::Quantity { value, .. } => literal_number(value),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => literal_number(expr).map(|number| -number),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => literal_number(expr),
        _ => None,
    }
}

/// Checks a `sleep` setting: it must be a `where` guard.
fn check_sleep(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let ExprKind::Where(guard) = &value.kind else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "sleep".to_string(),
            },
            "`sleep` must be a `where` guard, as in `sleep: where |v| < …`",
        ));
        return;
    };
    check_guard(world, declaration, "sleep", guard, diagnostics);
}

/// Checks a `target` setting: a named strategy call such as
/// `gpu_auto(precision: f32, tolerance: 1e-4)`. The target name and any
/// unknown arguments stay advisory; the known numeric arguments must be
/// dimensionless.
fn check_target(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let ExprKind::Call { callee, args } = &value.kind else {
        return;
    };
    let ExprKind::Ident(target) = &callee.kind else {
        return;
    };
    if target != "gpu_auto" {
        return;
    }
    for argument in args {
        let Argument::Named { name, value } = argument else {
            continue;
        };
        match name.as_str() {
            "precision" => check_precision(world, declaration, value, diagnostics),
            "tolerance" => {
                check_dimensionless_argument(world, declaration, "tolerance", value, diagnostics)
            }
            _ => {}
        }
    }
}

/// Checks a `surrogate` strategy expression. The implemented
/// `learned_operator(error_bound: …, enforce_conservation: …)` constructor has
/// a dimensionless positive error bound and a boolean conservation flag; other
/// constructors and argument names stay advisory.
fn check_surrogate(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let ExprKind::Call { callee, args } = &value.kind else {
        return;
    };
    let ExprKind::Ident(name) = &callee.kind else {
        return;
    };
    if name != "learned_operator" {
        return;
    }
    for argument in args {
        let Argument::Named { name, value } = argument else {
            continue;
        };
        match name.as_str() {
            "error_bound" => {
                check_dimensionless_argument(world, declaration, "error_bound", value, diagnostics);
                if let Some(number) = literal_number(value)
                    && !(number.is_finite() && number > 0.0)
                {
                    diagnostics.push(anchored(
                        error(
                            declaration,
                            DiagnosticKind::Dimensional {
                                detail: format!(
                                    "`error_bound` must be a positive number, found {number}"
                                ),
                            },
                            format!("`error_bound` must be a positive number, found {number}"),
                        ),
                        value.span,
                    ));
                }
            }
            "enforce_conservation" if !matches!(value.kind, ExprKind::Bool(_)) => {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::InvalidSolveSetting {
                            setting: "surrogate".to_string(),
                        },
                        "`enforce_conservation` must be `true` or `false`",
                    ),
                    value.span,
                ));
            }
            _ => {}
        }
    }
}

/// Checks that a `precision` argument names a precision rather than carrying a
/// physical dimension.
fn check_precision(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if matches!(&value.kind, ExprKind::Ident(_)) {
        return;
    }
    match world.scope.translate(value) {
        Ok(term) if term.dimension() != Dimension::dimensionless() => {
            diagnostics.push(anchored(
                error(
                    declaration,
                    DiagnosticKind::DimensionMismatch {
                        left: term.dimension(),
                        right: Dimension::dimensionless(),
                    },
                    format!(
                        "`precision` must be dimensionless, found `{}`",
                        term.dimension()
                    ),
                ),
                value.span,
            ));
        }
        _ => diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "target".to_string(),
            },
            "`precision` must name a precision such as `f32`, `f64` or `mixed_f32_f64`",
        )),
    }
}

/// Checks that a known target argument is a dimensionless scalar.
fn check_dimensionless_argument(
    world: &World,
    declaration: &str,
    argument: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match world.scope.translate(value) {
        Ok(term) => {
            if term.dimension() != Dimension::dimensionless() {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::DimensionMismatch {
                            left: term.dimension(),
                            right: Dimension::dimensionless(),
                        },
                        format!(
                            "`{argument}` must be dimensionless, found `{}`",
                            term.dimension()
                        ),
                    ),
                    value.span,
                ));
            } else if term.form() != Form::Point {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::TopologicalForm {
                            detail: format!("`{argument}` must be a scalar"),
                        },
                        format!("`{argument}` must be a scalar, found `{}`", term.form()),
                    ),
                    value.span,
                ));
            }
        }
        Err(found) => {
            if !found.message.contains("unknown unit") {
                diagnostics.push(classify_translation(declaration, found));
            }
        }
    }
}

/// Checks a recognised solve guard: its identifiers resolve, the guard is a
/// dimensionless comparison, and compared terms agree in dimension.
fn check_guard(
    world: &World,
    declaration: &str,
    setting: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    check_guard_parameters(world, declaration, value, diagnostics);
    check_guard_dimensions(world, declaration, setting, value, diagnostics);
}

/// Type-checks the operands of comparisons and logical connectives in a guard.
fn check_guard_dimensions(
    world: &World,
    declaration: &str,
    setting: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match &value.kind {
        ExprKind::Where(inner) => {
            check_guard_dimensions(world, declaration, setting, inner, diagnostics)
        }
        ExprKind::Unary {
            op: UnaryOp::Not,
            expr,
        } => check_guard_dimensions(world, declaration, setting, expr, diagnostics),
        ExprKind::Binary {
            op: BinOp::And | BinOp::Or,
            lhs,
            rhs,
        } => {
            check_guard_dimensions(world, declaration, setting, lhs, diagnostics);
            check_guard_dimensions(world, declaration, setting, rhs, diagnostics);
        }
        ExprKind::Binary {
            op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
            lhs,
            rhs,
        } => match (world.scope.translate(lhs), world.scope.translate(rhs)) {
            (Ok(left), Ok(right)) => {
                if left.dimension() != right.dimension() {
                    diagnostics.push(anchored(
                        error(
                            declaration,
                            DiagnosticKind::DimensionMismatch {
                                left: left.dimension(),
                                right: right.dimension(),
                            },
                            format!(
                                "guard compares `{}` with `{}`",
                                left.dimension(),
                                right.dimension()
                            ),
                        ),
                        value.span,
                    ));
                }
            }
            (Ok(_), Err(found)) | (Err(found), _) => {
                if !found.message.contains("unknown identifier")
                    && !found.message.contains("unknown unit")
                {
                    diagnostics.push(classify_translation(declaration, found));
                }
            }
        },
        ExprKind::Bool(_) => {}
        _ => match world.scope.translate(value) {
            Ok(term) if term.dimension() != Dimension::dimensionless() => {
                diagnostics.push(anchored(
                    error(
                        declaration,
                        DiagnosticKind::DimensionMismatch {
                            left: term.dimension(),
                            right: Dimension::dimensionless(),
                        },
                        format!(
                            "a guard must be a dimensionless comparison, found `{}`",
                            term.dimension()
                        ),
                    ),
                    value.span,
                ));
            }
            Ok(_) => diagnostics.push(error(
                declaration,
                DiagnosticKind::InvalidSolveSetting {
                    setting: setting.to_string(),
                },
                "a guard must be a comparison, as in `where |v| < …`",
            )),
            Err(_) => {}
        },
    }
}

fn check_boundary_variable(
    scope: &Scope,
    declaration: &str,
    base: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if !matches!(&base.kind, ExprKind::Ident(_) | ExprKind::Member { .. }) {
        return;
    }
    if scope.translate(base).is_ok() {
        return;
    }
    let name = dotted_name(base).unwrap_or_else(|| "boundary variable".to_string());
    diagnostics.push(anchored(
        error(
            declaration,
            DiagnosticKind::UndeclaredBoundaryVariable { name: name.clone() },
            format!("boundary variable `{name}` is not declared"),
        ),
        base.span,
    ));
}

fn check_guard_parameters(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for name in value_references(&world.scope, [value]) {
        if world.scope.symbol(&name).is_some() || is_builtin_name(&name) {
            continue;
        }
        diagnostics.push(error(
            declaration,
            DiagnosticKind::UndefinedReference { name: name.clone() },
            format!("guard references unknown parameter `{name}`"),
        ));
    }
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
            | "eulerian"
            | "lagrangian"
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
