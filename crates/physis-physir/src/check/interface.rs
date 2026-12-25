//! Interface and strategy checks: `couple` blocks, `solve` targets and
//! attribute-driven parameters.

use physis_core::Dimension;
use physis_syntax::ast::{Argument, BinOp, Couple, Expr, Solve, SolveClause, Stmt, UnaryOp};

use crate::calculus::{Form, Scope};
use crate::check::balance::{check_domain_set, classify_translation};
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
        match stmt {
            Stmt::Let { name, value, .. } => {
                if let Ok(term) = scope.translate(value) {
                    scope.define(name.clone(), term.statics());
                }
            }
            Stmt::Equation { lhs, rhs } => {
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
    }
    diagnostics
}

/// Checks a `solve` block: refinement and surrogate targets, guard
/// dimensions, and the `timestep` setting.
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
                check_guard(world, &solve.name, condition, &mut diagnostics);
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
            SolveClause::Setting { name, value } => match name.as_str() {
                "timestep" => check_timestep(world, &solve.name, value, &mut diagnostics),
                "sleep" => check_sleep(world, &solve.name, value, &mut diagnostics),
                _ => {}
            },
        }
    }
    diagnostics
}

/// Checks a `timestep` setting: `local_cfl(max_courant: …)` with a
/// dimensionless scalar courant limit.
fn check_timestep(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let Expr::Call { callee, args } = value else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "timestep".to_string(),
            },
            "`timestep` must call `local_cfl(max_courant: …)`",
        ));
        return;
    };
    let Expr::Ident(method) = callee.as_ref() else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "timestep".to_string(),
            },
            "`timestep` must call a named method; the supported method is `local_cfl`",
        ));
        return;
    };
    if method != "local_cfl" {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::UnknownTimestepMethod {
                name: method.clone(),
            },
            format!("unknown timestep method `{method}`; the supported method is `local_cfl`"),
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
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::DimensionMismatch {
                        left: term.dimension(),
                        right: Dimension::dimensionless(),
                    },
                    format!(
                        "`max_courant` must be dimensionless, found `{}`",
                        term.dimension()
                    ),
                ));
                return;
            }
            if term.form() != Form::Point {
                diagnostics.push(error(
                    declaration,
                    DiagnosticKind::TopologicalForm {
                        detail: "`max_courant` must be a scalar".to_string(),
                    },
                    format!("`max_courant` must be a scalar, found `{}`", term.form()),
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
    match expr {
        Expr::Number(text) => text.parse().ok(),
        Expr::Quantity { value, .. } => literal_number(value),
        Expr::Unary {
            op: UnaryOp::Neg,
            expr,
        } => literal_number(expr).map(|number| -number),
        Expr::Unary {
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
    let Expr::Where(guard) = value else {
        diagnostics.push(error(
            declaration,
            DiagnosticKind::InvalidSolveSetting {
                setting: "sleep".to_string(),
            },
            "`sleep` must be a `where` guard, as in `sleep: where |v| < …`",
        ));
        return;
    };
    check_guard(world, declaration, guard, diagnostics);
}

/// Checks a recognised solve guard: its identifiers resolve and compared terms
/// agree in dimension.
fn check_guard(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    check_guard_parameters(world, declaration, value, diagnostics);
    check_guard_dimensions(world, declaration, value, diagnostics);
}

/// Type-checks the operands of comparisons and logical connectives in a guard.
fn check_guard_dimensions(
    world: &World,
    declaration: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match value {
        Expr::Where(inner) => check_guard_dimensions(world, declaration, inner, diagnostics),
        Expr::Unary {
            op: UnaryOp::Not,
            expr,
        } => check_guard_dimensions(world, declaration, expr, diagnostics),
        Expr::Binary {
            op: BinOp::And | BinOp::Or,
            lhs,
            rhs,
        } => {
            check_guard_dimensions(world, declaration, lhs, diagnostics);
            check_guard_dimensions(world, declaration, rhs, diagnostics);
        }
        Expr::Binary {
            op: BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
            lhs,
            rhs,
        } => match (world.scope.translate(lhs), world.scope.translate(rhs)) {
            (Ok(left), Ok(right)) => {
                if left.dimension() != right.dimension() {
                    diagnostics.push(error(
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
                    ));
                }
            }
            (Ok(_), Err(found)) | (Err(found), _) => {
                if !found.message.contains("unknown identifier") {
                    diagnostics.push(classify_translation(declaration, found));
                }
            }
        },
        _ => {}
    }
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
