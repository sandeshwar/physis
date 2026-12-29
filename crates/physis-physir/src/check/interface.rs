//! Interface and strategy checks: `couple` blocks, `solve` targets and
//! attribute-driven parameters.

use physis_core::parse_unit;
use physis_syntax::ast::{BinOp, Couple, Expr, Law, Solve, SolveClause, Stmt};

use crate::calculus::{Form, Scope, Statics};
use crate::check::balance::{check_annotation, check_domain_set, classify_translation};
use crate::check::world::{
    World, domain_names, dotted_name, error, expressions_identifiers, restricted_variables,
};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// The named stress in a momentum balance of the form `… == ∇ · stress + …`.
/// The interface traction must use that same binding after a rename.
pub fn momentum_stress_binding(law: &Law) -> Option<&str> {
    if !law
        .conserves
        .iter()
        .any(|name| matches!(name.as_str(), "mass" | "momentum"))
    {
        return None;
    }
    law.body.iter().find_map(|statement| {
        let Stmt::Equation { rhs, .. } = statement else {
            return None;
        };
        let stress = match rhs {
            Expr::Binary {
                op: BinOp::Add,
                lhs,
                ..
            } => lhs.as_ref(),
            _ => rhs,
        };
        let Expr::Divergence(operand) = stress else {
            return None;
        };
        let Expr::Ident(name) = operand.as_ref() else {
            return None;
        };
        law.body
            .iter()
            .any(|statement| matches!(statement, Stmt::Let { name: id, .. } if name == id))
            .then_some(name.as_str())
    })
}

/// Interface quantities supplied by the solver. The fixed-reservoir limit
/// still uses the permeability symbol, even with no finite value bound.
fn interface_scope(world: &World, couple: &Couple) -> Scope {
    let mut scope = world.scope.clone();
    let mut define = |name: &str, unit: &str, form| {
        if scope.symbol(name).is_none() {
            let unit = parse_unit(unit).expect("valid interface unit");
            scope.define(name, Statics::new(*unit.dimension(), form, None));
        }
    };
    for name in domain_names(&couple.on) {
        if world.bodies.contains(&name) {
            if world.stresses.is_empty() {
                // Conduction-only modules can retain the reference interface.
                define("sigma", "Pa", Form::Symmetric2);
            }
            for stress in &world.stresses {
                define(stress, "Pa", Form::Symmetric2);
            }
            define(&format!("{name}.ext_force"), "N", Form::Edge);
            define(&format!("{name}.ext_torque"), "N*m", Form::Edge);
        }
    }
    if !world.reactions.is_empty() {
        define("permeability", "m/s", Form::Point);
        // The capillary example names the species itself in flux(O2),
        // with the two concentrations represented by O2_blood and O2_tissue.
        for name in world.species.keys() {
            define(name, "mol/m³", Form::Point);
        }
    }
    scope
}

/// Checks a `couple` block: declared boundary variables and dimensional
/// agreement across the shared boundary.
pub(crate) fn check_couple(world: &World, couple: &Couple) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    check_domain_set(world, &couple.name, &couple.on, &mut diagnostics);
    let mut scope = interface_scope(world, couple);
    for stmt in &couple.body {
        match stmt {
            Stmt::Let { name, value, ty } => match scope.translate(value) {
                Ok(term) => {
                    if let Some(ty) = ty {
                        check_annotation(&couple.name, name, ty, &term, &mut diagnostics);
                    }
                    scope.define(name.clone(), term.statics());
                }
                Err(found) => diagnostics.push(classify_translation(&couple.name, found)),
            },
            Stmt::Equation { lhs, rhs }
            | Stmt::Assign {
                target: lhs,
                value: rhs,
                ..
            } => {
                let mut translate = |expr: &Expr| match scope.translate(expr) {
                    Ok(term) => Some(term),
                    Err(found) => {
                        // Retain the specific diagnostic for missing boundary
                        // symbols without also reporting an unknown identifier.
                        let before = diagnostics.len();
                        for base in restricted_variables([expr]) {
                            check_boundary_variable(&scope, &couple.name, base, &mut diagnostics);
                        }
                        if diagnostics.len() == before {
                            diagnostics.push(classify_translation(&couple.name, found));
                        }
                        None
                    }
                };
                let (Some(left), Some(right)) = (translate(lhs), translate(rhs)) else {
                    continue;
                };
                if left.dimension() != right.dimension() {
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
