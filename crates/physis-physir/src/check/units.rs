//! Unit validation for declarations the dimensional checker does not
//! translate.
//!
//! Laws and couples translate their expressions through a calculus scope,
//! which already parses the units of the quantities it types. Every other
//! position — domain type arguments, attributes, bindings, field initialisers,
//! reaction entries, solve settings — reaches the checker as raw AST. This
//! module walks each declaration and reports any unit literal that
//! [`physis_core::parse_unit`] rejects, so a malformed unit cannot slip past
//! `physis check` just because its position is never translated.

use physis_core::parse_unit;
use physis_syntax::Span;
use physis_syntax::ast::{
    Argument, Binding, Body, Couple, Domain, Expr, ExprKind, Field, Function, Item, Law, Material,
    Member, Population, Reaction, Solve, SolveClause, Species, Stmt, StringPart,
};

use crate::check::world::error;
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Validates every unit literal in `item`, in source order.
pub(crate) fn check_item_units(item: &Item) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    match item {
        // The experiment schema checks units while converting to SI.
        Item::Experiment(_) => {}
        // So does building the blocks.
        Item::Block(_) => {}
        Item::Domain(domain) => check_domain(domain, &mut diagnostics),
        Item::Material(material) => check_material(material, &mut diagnostics),
        Item::Species(species) => check_species(species, &mut diagnostics),
        Item::Field(field) => check_field(&field.name, field, &mut diagnostics),
        Item::Body(body) => check_body(body, &mut diagnostics),
        Item::Population(population) => check_population(population, &mut diagnostics),
        Item::Law(law) => check_law(law, &mut diagnostics),
        Item::Reaction(reaction) => check_reaction(reaction, &mut diagnostics),
        Item::Couple(couple) => check_couple(couple, &mut diagnostics),
        Item::Solve(solve) => check_solve(solve, &mut diagnostics),
        Item::Function(function) => check_function(function, &mut diagnostics),
    }
    diagnostics
}

fn check_function(function: &Function, diagnostics: &mut Vec<CheckDiagnostic>) {
    for param in &function.params {
        if let Some(ty) = &param.ty
            && let Some(unit) = &ty.arg
        {
            check_unit(
                &function.name,
                &format!("the annotation of parameter `{}`", param.name),
                unit,
                None,
                diagnostics,
            );
        }
    }
    check_expr(
        &function.name,
        "the function body",
        &function.body,
        diagnostics,
    );
}

fn check_domain(domain: &Domain, diagnostics: &mut Vec<CheckDiagnostic>) {
    if let Some(unit) = &domain.ty.arg {
        check_unit(
            &domain.name,
            &format!("the coordinate unit of `{}`", domain.ty.name),
            unit,
            None,
            diagnostics,
        );
    }
    for attribute in &domain.attributes {
        if matches!(attribute.name.as_str(), "box" | "adaptive" | "inflow") {
            continue;
        }
        check_expr(
            &domain.name,
            &format!("attribute `{}`", attribute.name),
            &attribute.value,
            diagnostics,
        );
    }
}

fn check_material(material: &Material, diagnostics: &mut Vec<CheckDiagnostic>) {
    check_bindings(&material.name, &material.entries, diagnostics);
    for equation in &material.constitutive {
        check_expr(
            &material.name,
            &format!("constitutive `{}`", equation.target),
            &equation.value,
            diagnostics,
        );
    }
    for phase in &material.phases {
        check_bindings(&material.name, &phase.entries, diagnostics);
        for equation in &phase.constitutive {
            check_expr(
                &material.name,
                &format!(
                    "constitutive `{}` in phase `{}`",
                    equation.target, phase.name
                ),
                &equation.value,
                diagnostics,
            );
        }
    }
}

fn check_species(species: &Species, diagnostics: &mut Vec<CheckDiagnostic>) {
    check_bindings(&species.name, &species.entries, diagnostics);
}

fn check_reaction(reaction: &Reaction, diagnostics: &mut Vec<CheckDiagnostic>) {
    check_bindings(&reaction.name, &reaction.entries, diagnostics);
}

fn check_bindings(declaration: &str, bindings: &[Binding], diagnostics: &mut Vec<CheckDiagnostic>) {
    for binding in bindings {
        check_binding(declaration, "entry", binding, diagnostics);
    }
}

fn check_binding(
    declaration: &str,
    kind: &str,
    binding: &Binding,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    check_expr(
        declaration,
        &format!("{kind} `{}`", binding.name),
        &binding.value,
        diagnostics,
    );
}

fn check_field(declaration: &str, field: &Field, diagnostics: &mut Vec<CheckDiagnostic>) {
    if let Some(init) = &field.init {
        check_expr(
            declaration,
            &format!("initial value of field `{}`", field.name),
            init,
            diagnostics,
        );
    }
}

fn check_body(body: &Body, diagnostics: &mut Vec<CheckDiagnostic>) {
    for member in &body.entries {
        match member {
            Member::Field(field) => check_field(&body.name, field, diagnostics),
            Member::Property(binding) => {
                check_binding(&body.name, "property", binding, diagnostics);
            }
        }
    }
}

fn check_population(population: &Population, diagnostics: &mut Vec<CheckDiagnostic>) {
    for member in &population.entries {
        match member {
            Member::Field(field) => check_field(&population.name, field, diagnostics),
            Member::Property(binding) => {
                check_binding(&population.name, "property", binding, diagnostics);
            }
        }
    }
}

fn check_law(law: &Law, diagnostics: &mut Vec<CheckDiagnostic>) {
    for stmt in &law.body {
        if let Stmt::Assign { target, value, .. } = stmt {
            check_expr(&law.name, "assignment target", target, diagnostics);
            check_expr(&law.name, "assignment value", value, diagnostics);
        }
    }
}

fn check_couple(couple: &Couple, diagnostics: &mut Vec<CheckDiagnostic>) {
    for stmt in &couple.body {
        check_stmt(&couple.name, stmt, diagnostics);
    }
}

fn check_solve(solve: &Solve, diagnostics: &mut Vec<CheckDiagnostic>) {
    check_expr(&solve.name, "horizon", &solve.horizon, diagnostics);
    for clause in &solve.clauses {
        match clause {
            SolveClause::Refine { condition, .. } => {
                check_expr(&solve.name, "refine condition", condition, diagnostics);
            }
            SolveClause::Setting { name, value } => {
                check_expr(
                    &solve.name,
                    &format!("setting `{name}`"),
                    value,
                    diagnostics,
                );
            }
            SolveClause::Surrogate { via, .. } => {
                check_expr(&solve.name, "surrogate", via, diagnostics);
            }
        }
    }
}

fn check_stmt(declaration: &str, stmt: &Stmt, diagnostics: &mut Vec<CheckDiagnostic>) {
    match stmt {
        Stmt::Let {
            name, ty, value, ..
        } => {
            if let Some(unit) = ty.as_ref().and_then(|ty| ty.arg.as_deref()) {
                check_unit(
                    declaration,
                    &format!("annotation of `let {name}`"),
                    unit,
                    None,
                    diagnostics,
                );
            }
            check_expr(
                declaration,
                &format!("value of `let {name}`"),
                value,
                diagnostics,
            );
        }
        Stmt::Equation { lhs, rhs, .. } => {
            check_expr(declaration, "equation left side", lhs, diagnostics);
            check_expr(declaration, "equation right side", rhs, diagnostics);
        }
        Stmt::Assign { target, value, .. } => {
            check_expr(declaration, "assignment target", target, diagnostics);
            check_expr(declaration, "assignment value", value, diagnostics);
        }
    }
}

fn check_expr(declaration: &str, place: &str, expr: &Expr, diagnostics: &mut Vec<CheckDiagnostic>) {
    match &expr.kind {
        ExprKind::Quantity { value, unit } => {
            check_unit(declaration, place, &unit.text, Some(expr.span), diagnostics);
            check_expr(declaration, place, value, diagnostics);
        }
        ExprKind::Tuple(items) => {
            for item in items {
                check_expr(declaration, place, item, diagnostics);
            }
        }
        ExprKind::Unary { expr, .. }
        | ExprKind::Grad(expr)
        | ExprKind::Divergence(expr)
        | ExprKind::Curl(expr)
        | ExprKind::MaterialDerivative(expr)
        | ExprKind::FrameConversion { expr, .. }
        | ExprKind::Abs(expr)
        | ExprKind::Where(expr)
        | ExprKind::Restrict { base: expr, .. }
        | ExprKind::Partial { expr, .. } => check_expr(declaration, place, expr, diagnostics),
        ExprKind::Binary { lhs, rhs, .. } => {
            check_expr(declaration, place, lhs, diagnostics);
            check_expr(declaration, place, rhs, diagnostics);
        }
        ExprKind::Call { callee, args } => {
            check_expr(declaration, place, callee, diagnostics);
            for arg in args {
                match arg {
                    Argument::Positional(expr) | Argument::Named { value: expr, .. } => {
                        check_expr(declaration, place, expr, diagnostics);
                    }
                }
            }
        }
        ExprKind::Member { base, .. } => check_expr(declaration, place, base, diagnostics),
        ExprKind::Index { base, index } => {
            check_expr(declaration, place, base, diagnostics);
            check_expr(declaration, place, index, diagnostics);
        }
        ExprKind::Integral { integrand, .. } => {
            check_expr(declaration, place, integrand, diagnostics)
        }
        ExprKind::InterpolatedString(parts) => {
            for part in parts {
                if let StringPart::Expr(expr) = part {
                    check_expr(declaration, place, expr, diagnostics);
                }
            }
        }
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::GradOp => {}
    }
}

fn check_unit(
    declaration: &str,
    place: &str,
    unit: &str,
    span: Option<Span>,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if parse_unit(unit).is_err() {
        let mut diagnostic = error(
            declaration,
            DiagnosticKind::UnitNotParseable {
                unit: unit.to_string(),
            },
            format!("{place} has an unparseable unit `{unit}`"),
        );
        if let Some(span) = span {
            diagnostic.fill_span(span);
        }
        diagnostics.push(diagnostic);
    }
}
