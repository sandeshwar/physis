//! Interface and strategy checks: `couple` blocks, `solve` targets and
//! attribute-driven parameters.

use physis_syntax::ast::{Couple, Expr, Solve, SolveClause, Stmt};

use crate::calculus::Scope;
use crate::check::balance::check_domain_set;
use crate::check::world::{
    World, dotted_name, error, expressions_identifiers, restricted_variables,
};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Checks a `couple` block: declared boundary variables and dimensional
/// agreement across the shared boundary.
pub(crate) fn check_couple(world: &World, couple: &Couple) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    check_domain_set(world, &couple.name, &couple.on, &mut diagnostics);
    let mut scope = world.scope.clone();
    for stmt in &couple.body {
        let before = diagnostics.len();
        match stmt {
            Stmt::Let { name, value, .. } => {
                if let Ok(term) = scope.translate(value) {
                    scope.define(name.clone(), term.statics());
                }
            }
            Stmt::Equation { lhs, rhs, .. } => {
                for base in restricted_variables([lhs, rhs]) {
                    check_boundary_variable(&scope, &couple.name, base, &mut diagnostics);
                }
                if let (Ok(left), Ok(right)) = (scope.translate(lhs), scope.translate(rhs))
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
            }
            Stmt::Assign { .. } => {}
        }
        for diagnostic in &mut diagnostics[before..] {
            diagnostic.fill_span(stmt.span());
        }
    }
    diagnostics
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
