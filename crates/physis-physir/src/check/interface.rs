//! Interface and strategy checks: `couple` blocks, `solve` targets and
//! attribute-driven parameters.

use physis_core::{Dimension, parse_unit};
use physis_syntax::ast::{
    Argument, BinOp, Couple, DomainSet, Expr, Solve, SolveClause, Stmt, TypeRef, UnaryOp,
};

use crate::calculus::{Form, Scope, Statics, Term};
use crate::check::balance::check_domain_set;
use crate::check::world::{
    World, dotted_name, error, expressions_identifiers, restricted_variables, statics_from_type_ref,
};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Checks a `couple` block: declared boundary variables and dimensional
/// agreement across the shared boundary.
pub(crate) fn check_couple(world: &World, couple: &Couple) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    check_domain_set(world, &couple.name, &couple.on, &mut diagnostics);
    check_interface_surface(couple, &mut diagnostics);
    let mut scope = world.scope.clone();
    for (name, statics) in &world.law_locals {
        scope.define(name.clone(), *statics);
    }
    for stmt in &couple.body {
        match stmt {
            Stmt::Let {
                name, ty, value, ..
            } => {
                if let Ok(term) = scope.translate(value) {
                    if let Some(ty) = ty {
                        check_couple_annotation(&couple.name, name, ty, &term, &mut diagnostics);
                    }
                    scope.define(name.clone(), term.statics());
                }
            }
            Stmt::Equation { lhs, rhs } => {
                for base in restricted_variables([lhs, rhs]) {
                    check_boundary_variable(&scope, &couple.name, base, &mut diagnostics);
                }
                let left = scope.translate(lhs);
                let right = scope.translate(rhs);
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
                check_flux_continuity(
                    &couple.name,
                    &couple.surface,
                    lhs,
                    rhs,
                    left.as_ref().ok(),
                    right.as_ref().ok(),
                    &mut diagnostics,
                );
            }
            Stmt::Assign { .. } => {}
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
    let is_flux = |expr: &Expr, term: Option<&Term>| {
        contains_flux_marker(expr) || term.is_some_and(|term| term.form() == Form::Face)
    };
    if !is_flux(lhs, left) && !is_flux(rhs, right) {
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

/// Whether an expression is written as a flux: a `flux(…)` call or a normal
/// component `… · n_out`.
fn contains_flux_marker(expr: &Expr) -> bool {
    match expr {
        Expr::Call { callee, args } => {
            matches!(callee.as_ref(), Expr::Ident(name) if name == "flux")
                || contains_flux_marker(callee)
                || args.iter().any(|arg| match arg {
                    Argument::Positional(expr) | Argument::Named { value: expr, .. } => {
                        contains_flux_marker(expr)
                    }
                })
        }
        Expr::Ident(name) => name == "n_out",
        Expr::Member { base, .. }
        | Expr::Unary { expr: base, .. }
        | Expr::Grad(base)
        | Expr::Divergence(base)
        | Expr::Curl(base)
        | Expr::MaterialDerivative(base)
        | Expr::Abs(base)
        | Expr::Where(base)
        | Expr::Restrict { base, .. }
        | Expr::Partial { expr: base, .. }
        | Expr::Quantity { value: base, .. } => contains_flux_marker(base),
        Expr::Binary { lhs, rhs, .. } => contains_flux_marker(lhs) || contains_flux_marker(rhs),
        Expr::Tuple(items) => items.iter().any(contains_flux_marker),
        Expr::Integral { integrand, .. } => contains_flux_marker(integrand),
        Expr::Number(_) | Expr::Bool(_) | Expr::String(_) | Expr::GradOp => false,
    }
}

/// The explicit orientation sign of an expression: `Some(true)` when it is
/// written negated, `Some(false)` when not, and `None` when additive terms
/// disagree and the sign cannot be read from syntax.
fn explicit_negation(expr: &Expr) -> Option<bool> {
    match expr {
        Expr::Unary {
            op: UnaryOp::Neg,
            expr: inner,
        } => explicit_negation(inner).map(|negated| !negated),
        Expr::Unary {
            op: UnaryOp::Pos | UnaryOp::Not,
            expr: inner,
        } => explicit_negation(inner),
        Expr::Binary {
            op: BinOp::Mul | BinOp::Div | BinOp::Dot | BinOp::Cross,
            lhs,
            rhs,
        } => Some(explicit_negation(lhs)? ^ explicit_negation(rhs)?),
        Expr::Binary {
            op: BinOp::Add | BinOp::Sub,
            lhs,
            rhs,
        } => {
            let left = explicit_negation(lhs)?;
            let right = explicit_negation(rhs)?;
            (left == right).then_some(left)
        }
        Expr::Binary { lhs, rhs, .. } => Some(explicit_negation(lhs)? ^ explicit_negation(rhs)?),
        Expr::Call { callee, args } => {
            let mut negated = explicit_negation(callee)?;
            for arg in args {
                let expr = match arg {
                    Argument::Positional(expr) | Argument::Named { value: expr, .. } => expr,
                };
                negated ^= explicit_negation(expr)?;
            }
            Some(negated)
        }
        Expr::Tuple(items) => {
            let mut negated = false;
            for item in items {
                negated ^= explicit_negation(item)?;
            }
            Some(negated)
        }
        Expr::Member { base, .. }
        | Expr::Grad(base)
        | Expr::Divergence(base)
        | Expr::Curl(base)
        | Expr::MaterialDerivative(base)
        | Expr::Abs(base)
        | Expr::Where(base)
        | Expr::Restrict { base, .. }
        | Expr::Partial { expr: base, .. }
        | Expr::Quantity { value: base, .. } => explicit_negation(base),
        Expr::Integral { integrand, .. } => explicit_negation(integrand),
        Expr::Ident(_) | Expr::Number(_) | Expr::Bool(_) | Expr::String(_) | Expr::GradOp => {
            Some(false)
        }
    }
}

fn pressure() -> Dimension {
    *parse_unit("Pa").expect("Pa is a valid unit").dimension()
}

/// Checks a `solve` block: refinement and surrogate targets and the parameters
/// their guards mention.
pub(crate) fn check_solve(world: &World, solve: &Solve) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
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
                check_guard_parameters(world, &solve.name, condition, &mut diagnostics);
            }
            SolveClause::Surrogate { target, .. } => {
                if !world.laws.contains(target) && !world.reactions.contains(target) {
                    diagnostics.push(error(
                        &solve.name,
                        DiagnosticKind::UndefinedReference {
                            name: target.clone(),
                        },
                        format!("surrogate target `{target}` is not a declared law or reaction"),
                    ));
                }
            }
            SolveClause::Setting { name, value } => {
                if name == "sleep" {
                    check_guard_parameters(world, &solve.name, value, &mut diagnostics);
                }
            }
        }
    }
    diagnostics
}

fn check_boundary_variable(
    scope: &Scope,
    declaration: &str,
    base: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if !matches!(base, Expr::Ident(_) | Expr::Member { .. }) {
        return;
    }
    if scope.translate(base).is_ok() {
        return;
    }
    let name = dotted_name(base).unwrap_or_else(|| "boundary variable".to_string());
    diagnostics.push(error(
        declaration,
        DiagnosticKind::UndeclaredBoundaryVariable { name: name.clone() },
        format!("boundary variable `{name}` is not declared"),
    ));
}

fn check_guard_parameters(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    for name in expressions_identifiers([value]) {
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
