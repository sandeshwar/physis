//! Canonical printer for the Physis AST.
//!
//! The printer is precedence-aware so reparsing its output reconstructs the
//! same tree, and it is idempotent: formatting a parsed module twice yields
//! the same text.

mod blocks;

use crate::ast::{
    Argument, AssignOp, Attribute, BinOp, Binding, Body, Constitutive, Couple, Dimension, Domain,
    DomainSet, Expr, ExprKind, Field, FieldType, Frame, Function, Item, Law, Material, Member,
    Phase, Population, Reaction, Solve, SolveClause, Species, Stmt, StoichTerm, StringPart,
    TypeRef, UnaryOp,
};

const INDENT: &str = "    ";

const P_OR: u8 = 1;
const P_AND: u8 = 2;
const P_CMP: u8 = 3;
const P_RANGE: u8 = 4;
const P_ADD: u8 = 5;
const P_MUL: u8 = 6;
const P_UNARY: u8 = 7;
const P_POW: u8 = 8;
const P_POSTFIX: u8 = 9;

/// Renders a module back to canonical Physis source.
pub fn format(items: &[Item]) -> String {
    let mut out = String::new();
    for (index, item) in items.iter().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        format_item(&mut out, item);
        out.push('\n');
    }
    out
}

fn format_item(out: &mut String, item: &Item) {
    match item {
        Item::Experiment(experiment) => {
            out.push_str("experiment ");
            out.push_str(&experiment.model);
            out.push_str(" {\n");
            format_bindings(out, &experiment.entries);
            out.push('}');
        }
        Item::Domain(domain) => format_domain(out, domain),
        Item::Material(material) => format_material(out, material),
        Item::Species(species) => format_species(out, species),
        Item::Field(field) => format_field(out, field),
        Item::Body(body) => format_body(out, body),
        Item::Population(population) => format_population(out, population),
        Item::Law(law) => format_law(out, law),
        Item::Reaction(reaction) => format_reaction(out, reaction),
        Item::Couple(couple) => format_couple(out, couple),
        Item::Solve(solve) => format_solve(out, solve),
        Item::Function(function) => format_function(out, function),
        Item::Block(block) => blocks::format_block(out, block),
    }
}

fn format_domain(out: &mut String, domain: &Domain) {
    out.push_str("domain ");
    out.push_str(&domain.name);
    out.push_str(" : ");
    write_type_ref(out, &domain.ty);
    if let Some(target) = &domain.embedded_in {
        out.push_str(" embedded_in ");
        out.push_str(target);
    }
    if !domain.attributes.is_empty() {
        out.push_str(" [");
        for (index, attribute) in domain.attributes.iter().enumerate() {
            if index > 0 {
                out.push_str(", ");
            }
            write_attribute(out, attribute);
        }
        out.push(']');
    }
}

fn write_attribute(out: &mut String, attribute: &Attribute) {
    out.push_str(&attribute.name);
    out.push_str(": ");
    write_expr(out, &attribute.value, 0);
}

fn format_material(out: &mut String, material: &Material) {
    out.push_str("material ");
    out.push_str(&material.name);
    out.push_str(" {\n");
    format_bindings(out, &material.entries);
    format_constitutive_at(out, &material.constitutive, 1);
    for phase in &material.phases {
        format_phase(out, phase);
    }
    out.push('}');
}

fn format_phase(out: &mut String, phase: &Phase) {
    out.push_str(INDENT);
    out.push_str("phase ");
    out.push_str(&phase.name);
    out.push_str(" {\n");
    format_bindings_at(out, &phase.entries, 2);
    format_constitutive_at(out, &phase.constitutive, 2);
    out.push_str(INDENT);
    out.push_str("}\n");
}

fn format_constitutive_at(out: &mut String, equations: &[Constitutive], depth: usize) {
    for equation in equations {
        for _ in 0..depth {
            out.push_str(INDENT);
        }
        out.push_str("constitutive ");
        out.push_str(&equation.target);
        out.push_str(" = ");
        write_expr(out, &equation.value, 0);
        out.push('\n');
    }
}

fn format_bindings(out: &mut String, entries: &[Binding]) {
    format_bindings_at(out, entries, 1);
}

fn format_bindings_at(out: &mut String, entries: &[Binding], depth: usize) {
    for (index, entry) in entries.iter().enumerate() {
        for _ in 0..depth {
            out.push_str(INDENT);
        }
        out.push_str(&entry.name);
        out.push_str(": ");
        write_expr(out, &entry.value, 0);
        if let Some(frame) = entry.frame {
            out.push_str(" [frame: ");
            out.push_str(frame.as_str());
            out.push(']');
        }
        if index + 1 < entries.len() {
            out.push(',');
        }
        out.push('\n');
    }
}

fn format_species(out: &mut String, species: &Species) {
    out.push_str("species ");
    out.push_str(&species.name);
    if let (Some(relation), Some(domain)) = (&species.relation, &species.domain) {
        out.push(' ');
        out.push_str(relation);
        out.push(' ');
        out.push_str(domain);
    }
    if species.entries.is_empty() {
        return;
    }
    out.push_str(" {\n");
    format_bindings(out, &species.entries);
    out.push('}');
}

fn format_field(out: &mut String, field: &Field) {
    out.push_str("field ");
    out.push_str(&field.name);
    out.push_str(" : ");
    write_field_type(out, &field.ty);
    if let Some(frame) = field.frame {
        out.push_str(" [frame: ");
        out.push_str(frame.as_str());
        out.push(']');
    }
    if let Some(domain) = &field.over {
        out.push_str(" over ");
        out.push_str(domain);
    }
    if let Some(init) = &field.init {
        out.push_str(" = ");
        write_expr(out, init, 0);
    }
}

fn write_field_type(out: &mut String, ty: &FieldType) {
    out.push_str(&ty.name);
    if let Some(reaction) = &ty.reaction {
        out.push('<');
        out.push_str(&reaction.source);
        out.push_str(" -> ");
        out.push_str(&reaction.target);
        out.push('>');
    }
    if let Some(unit) = &ty.unit {
        write_dimension(out, unit);
    }
    if let Some(marker) = &ty.marker {
        out.push_str(" @");
        out.push_str(marker);
    }
}

fn write_type_ref(out: &mut String, ty: &TypeRef) {
    out.push_str(&ty.name);
    if let Some(arg) = &ty.arg {
        out.push('<');
        out.push_str(arg);
        out.push('>');
    }
}

fn write_dimension(out: &mut String, dimension: &Dimension) {
    out.push('<');
    out.push_str(&dimension.text);
    out.push('>');
}

fn format_body(out: &mut String, body: &Body) {
    out.push_str("body ");
    out.push_str(&body.name);
    out.push_str(" : ");
    write_type_ref(out, &body.ty);
    out.push_str(" {\n");
    format_members(out, &body.entries);
    out.push('}');
}

fn format_population(out: &mut String, population: &Population) {
    out.push_str("population ");
    out.push_str(&population.name);
    out.push_str(" : ");
    write_type_ref(out, &population.ty);
    if let Some(domain) = &population.over {
        out.push_str(" over ");
        out.push_str(domain);
    }
    if population.entries.is_empty() {
        return;
    }
    out.push_str(" {\n");
    format_members(out, &population.entries);
    out.push('}');
}

fn format_members(out: &mut String, entries: &[Member]) {
    for (index, member) in entries.iter().enumerate() {
        out.push_str(INDENT);
        match member {
            Member::Field(field) => format_field(out, field),
            Member::Property(binding) => {
                out.push_str(&binding.name);
                out.push_str(": ");
                write_expr(out, &binding.value, 0);
            }
        }
        if index + 1 < entries.len() {
            out.push(',');
        }
        out.push('\n');
    }
}

fn format_function(out: &mut String, function: &Function) {
    out.push_str("function ");
    out.push_str(&function.name);
    out.push('(');
    for (index, param) in function.params.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&param.name);
        if let Some(ty) = &param.ty {
            out.push_str(": ");
            write_type_ref(out, ty);
        }
    }
    out.push(')');
    out.push_str(" = ");
    write_expr(out, &function.body, 0);
}

fn format_law(out: &mut String, law: &Law) {
    out.push_str("law ");
    out.push_str(&law.name);
    out.push('(');
    for (index, param) in law.params.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(&param.name);
        out.push_str(": ");
        write_type_ref(out, &param.ty);
    }
    out.push(')');
    if let Some(over) = &law.over {
        out.push_str(" over ");
        write_domain_set(out, over);
    }
    if !law.conserves.is_empty() {
        out.push_str(" conserves ");
        write_name_list(out, &law.conserves);
    }
    out.push_str(" {\n");
    format_statements(out, &law.body);
    out.push('}');
}

fn write_name_list(out: &mut String, names: &[String]) {
    for (index, name) in names.iter().enumerate() {
        if index > 0 {
            out.push_str(", ");
        }
        out.push_str(name);
    }
}

fn format_statements(out: &mut String, body: &[Stmt]) {
    for (index, statement) in body.iter().enumerate() {
        // A newline is whitespace. Without a delimiter a following signed
        // left-hand side can become part of the preceding right-hand side.
        if index > 0 {
            out.push_str(";\n");
        }
        out.push_str(INDENT);
        match statement {
            Stmt::Let {
                name, ty, value, ..
            } => {
                out.push_str("let ");
                out.push_str(name);
                if let Some(ty) = ty {
                    out.push_str(" : ");
                    write_type_ref(out, ty);
                }
                out.push_str(" = ");
                write_expr(out, value, 0);
            }
            Stmt::Equation { lhs, rhs, .. } => {
                write_expr(out, lhs, P_CMP + 1);
                out.push_str(" == ");
                write_expr(out, rhs, 0);
            }
            Stmt::Assign {
                target, op, value, ..
            } => {
                write_expr(out, target, P_CMP + 1);
                out.push(' ');
                out.push_str(match op {
                    AssignOp::Set => "=",
                    AssignOp::Add => "+=",
                    AssignOp::Sub => "-=",
                });
                out.push(' ');
                write_expr(out, value, 0);
            }
        }
    }
    if !body.is_empty() {
        out.push('\n');
    }
}

fn format_reaction(out: &mut String, reaction: &Reaction) {
    out.push_str("reaction ");
    out.push_str(&reaction.name);
    if let Some(over) = &reaction.over {
        out.push_str(" over ");
        write_domain_set(out, over);
    }
    if !reaction.conserves.is_empty() {
        out.push_str(" conserves ");
        write_name_list(out, &reaction.conserves);
    }
    out.push_str(" {\n");
    out.push_str(INDENT);
    write_terms(out, &reaction.reactants);
    out.push_str(" -> ");
    write_terms(out, &reaction.products);
    out.push('\n');
    format_bindings(out, &reaction.entries);
    out.push('}');
}

fn write_terms(out: &mut String, terms: &[StoichTerm]) {
    for (index, term) in terms.iter().enumerate() {
        if index > 0 {
            out.push_str(" + ");
        }
        if let Some(coefficient) = &term.coefficient {
            out.push_str(coefficient);
            out.push(' ');
        }
        out.push_str(&term.species);
    }
}

fn format_couple(out: &mut String, couple: &Couple) {
    out.push_str("couple ");
    out.push_str(&couple.name);
    out.push_str(" on ");
    out.push_str(&couple.surface);
    out.push_str(" = ");
    write_domain_set(out, &couple.on);
    out.push_str(" {\n");
    format_statements(out, &couple.body);
    out.push('}');
}

fn format_solve(out: &mut String, solve: &Solve) {
    out.push_str("solve ");
    out.push_str(&solve.name);
    out.push_str(" for ");
    write_expr(out, &solve.horizon, 0);
    out.push_str(" {\n");
    for clause in &solve.clauses {
        out.push_str(INDENT);
        match clause {
            SolveClause::Refine { target, condition } => {
                out.push_str("refine ");
                out.push_str(target);
                out.push_str(" where ");
                write_expr(out, condition, 0);
            }
            SolveClause::Setting { name, value } => {
                out.push_str(name);
                out.push_str(" : ");
                write_expr(out, value, 0);
            }
            SolveClause::Surrogate { target, via } => {
                out.push_str("surrogate ");
                out.push_str(target);
                out.push_str(" via ");
                write_expr(out, via, 0);
            }
        }
        out.push('\n');
    }
    out.push('}');
}

// ----- domain sets -------------------------------------------------------

fn write_domain_set(out: &mut String, set: &DomainSet) {
    write_domain_set_prec(out, set, 0);
}

fn write_domain_set_prec(out: &mut String, set: &DomainSet, min: u8) {
    match set {
        DomainSet::Name(name) => out.push_str(name),
        DomainSet::Boundary(inner) => {
            out.push('∂');
            write_domain_set_prec(out, inner, 3);
        }
        DomainSet::Diff(lhs, rhs) => {
            let wrap = 1 < min;
            if wrap {
                out.push('(');
            }
            write_domain_set_prec(out, lhs, 1);
            out.push_str(" \\ ");
            write_domain_set_prec(out, rhs, 2);
            if wrap {
                out.push(')');
            }
        }
        DomainSet::Inter(lhs, rhs) => {
            let wrap = 2 < min;
            if wrap {
                out.push('(');
            }
            write_domain_set_prec(out, lhs, 2);
            out.push_str(" ∩ ");
            write_domain_set_prec(out, rhs, 3);
            if wrap {
                out.push(')');
            }
        }
        DomainSet::Union(lhs, rhs) => {
            let wrap = 2 < min;
            if wrap {
                out.push('(');
            }
            write_domain_set_prec(out, lhs, 2);
            out.push_str(" ∪ ");
            write_domain_set_prec(out, rhs, 3);
            if wrap {
                out.push(')');
            }
        }
    }
}

// ----- expressions -------------------------------------------------------

fn write_expr(out: &mut String, expr: &Expr, min: u8) {
    let precedence = expr_prec(expr);
    let wrap = precedence < min;
    if wrap {
        out.push('(');
    }
    match &expr.kind {
        ExprKind::Ident(name) => out.push_str(name),
        ExprKind::Number(text) => out.push_str(text),
        ExprKind::Bool(value) => out.push_str(if *value { "true" } else { "false" }),
        ExprKind::String(value) => write_string(out, value),
        ExprKind::InterpolatedString(parts) => {
            out.push('"');
            for part in parts {
                match part {
                    StringPart::Literal(text) => write_string_body(out, text),
                    StringPart::Expr(expr) => {
                        out.push('{');
                        write_expr(out, expr, 0);
                        out.push('}');
                    }
                }
            }
            out.push('"');
        }
        ExprKind::Tuple(items) => {
            out.push('(');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_expr(out, item, 0);
            }
            if items.len() == 1 {
                out.push(',');
            }
            out.push(')');
        }
        ExprKind::Quantity { value, unit } => {
            if matches!(&value.kind, ExprKind::Number(_) | ExprKind::Tuple(_)) {
                write_expr(out, value, 0);
            } else {
                out.push('(');
                write_expr(out, value, 0);
                out.push(')');
            }
            write_dimension(out, unit);
        }
        ExprKind::Unary { op, expr } => {
            out.push_str(match op {
                UnaryOp::Neg => "-",
                UnaryOp::Pos => "+",
                UnaryOp::Not => "!",
            });
            write_expr(out, expr, P_UNARY);
        }
        ExprKind::Binary { op, lhs, rhs } => {
            let binding = bin_prec(*op);
            let (left_min, right_min) = if is_right_assoc(*op) {
                (binding + 1, binding)
            } else {
                (binding, binding + 1)
            };
            if *op == BinOp::Mul && is_advection_group(lhs) {
                out.push('(');
                write_expr(out, lhs, 0);
                out.push(')');
            } else {
                write_expr(out, lhs, left_min);
            }
            out.push_str(bin_symbol(*op));
            write_expr(out, rhs, right_min);
        }
        ExprKind::Call { callee, args } => {
            write_expr(out, callee, P_POSTFIX);
            out.push('(');
            for (index, arg) in args.iter().enumerate() {
                if index > 0 {
                    out.push_str(", ");
                }
                write_argument(out, arg);
            }
            out.push(')');
        }
        ExprKind::Member { base, name } => {
            write_expr(out, base, P_POSTFIX);
            out.push('.');
            out.push_str(name);
        }
        ExprKind::Index { base, index } => {
            write_expr(out, base, P_POSTFIX);
            out.push('[');
            write_expr(out, index, 0);
            out.push(']');
        }
        ExprKind::Restrict { base, surface } => {
            write_expr(out, base, P_POSTFIX);
            out.push_str("|_");
            out.push_str(surface);
        }
        ExprKind::Grad(inner) => {
            out.push('∇');
            // A sign following a bare nabla starts a binary expression.
            let min = if matches!(inner.kind, ExprKind::Unary { .. }) {
                P_UNARY + 1
            } else {
                P_UNARY
            };
            write_expr(out, inner, min);
        }
        ExprKind::GradOp => out.push('∇'),
        ExprKind::Divergence(inner) => {
            out.push_str("∇ · ");
            write_expr(out, inner, P_UNARY);
        }
        ExprKind::Curl(inner) => {
            out.push_str("∇ × ");
            write_expr(out, inner, P_UNARY);
        }
        ExprKind::Partial { var, expr } => {
            out.push('∂');
            write_expr(out, expr, P_UNARY);
            out.push_str("/∂");
            out.push_str(var);
        }
        ExprKind::MaterialDerivative(inner) => {
            out.push_str("D/Dt(");
            write_expr(out, inner, 0);
            out.push(')');
        }
        ExprKind::FrameConversion { target, expr } => {
            out.push_str(match target {
                Frame::Eulerian => "eulerian(",
                Frame::Lagrangian => "lagrangian(",
            });
            write_expr(out, expr, 0);
            out.push(')');
        }
        ExprKind::Integral {
            surface,
            integrand,
            measure,
        } => {
            out.push('∫');
            if let Some(surface) = surface {
                out.push('_');
                out.push_str(surface);
            }
            out.push(' ');
            write_expr(out, integrand, 0);
            if let Some(measure) = measure {
                out.push(' ');
                out.push_str(measure);
            }
        }
        ExprKind::Abs(inner) => {
            out.push('|');
            let start = out.len();
            write_expr(out, inner, P_OR + 1);
            // Adjacent bars form the logical-or token, including when a
            // nested magnitude is the first or last operand of a sum.
            if out[start..].starts_with('|') || out.ends_with('|') {
                out.insert(start, '(');
                out.push(')');
            }
            out.push('|');
        }
        ExprKind::Where(inner) => {
            out.push_str("where ");
            write_expr(out, inner, P_OR);
        }
    }
    if wrap {
        out.push(')');
    }
}

fn write_argument(out: &mut String, arg: &Argument) {
    match arg {
        Argument::Positional(value) => write_expr(out, value, 0),
        Argument::Named { name, value } => {
            out.push_str(name);
            out.push_str(": ");
            write_expr(out, value, 0);
        }
    }
}

fn write_string(out: &mut String, value: &str) {
    out.push('"');
    write_string_body(out, value);
    out.push('"');
}

fn write_string_body(out: &mut String, value: &str) {
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            other => out.push(other),
        }
    }
}

fn expr_prec(expr: &Expr) -> u8 {
    match &expr.kind {
        ExprKind::Where(_) | ExprKind::Integral { measure: None, .. } => 0,
        ExprKind::Binary { op, .. } => bin_prec(*op),
        ExprKind::Unary { .. }
        | ExprKind::Grad(_)
        | ExprKind::Divergence(_)
        | ExprKind::Curl(_)
        | ExprKind::Partial { .. }
        | ExprKind::MaterialDerivative(_)
        | ExprKind::FrameConversion { .. }
        | ExprKind::Integral {
            measure: Some(_), ..
        }
        | ExprKind::Abs(_) => P_UNARY,
        ExprKind::Call { .. }
        | ExprKind::Member { .. }
        | ExprKind::Index { .. }
        | ExprKind::Restrict { .. } => P_POSTFIX,
        ExprKind::Ident(_)
        | ExprKind::Number(_)
        | ExprKind::Bool(_)
        | ExprKind::String(_)
        | ExprKind::InterpolatedString(_)
        | ExprKind::Tuple(_)
        | ExprKind::Quantity { .. }
        | ExprKind::GradOp => 10,
    }
}

fn bin_prec(op: BinOp) -> u8 {
    match op {
        BinOp::Or => P_OR,
        BinOp::And => P_AND,
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => P_CMP,
        BinOp::Range => P_RANGE,
        BinOp::Add | BinOp::Sub => P_ADD,
        BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Dot | BinOp::Cross => P_MUL,
        BinOp::Pow => P_POW,
    }
}

fn is_right_assoc(op: BinOp) -> bool {
    matches!(op, BinOp::Pow)
}

fn is_advection_group(expr: &Expr) -> bool {
    matches!(
        &expr.kind,
        ExprKind::Binary {
            op: BinOp::Dot,
            rhs,
            ..
        } if matches!(&rhs.kind, ExprKind::GradOp)
    )
}

fn bin_symbol(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => " + ",
        BinOp::Sub => " - ",
        BinOp::Mul => " * ",
        BinOp::Div => " / ",
        BinOp::Mod => " % ",
        BinOp::Dot => " · ",
        BinOp::Cross => " × ",
        BinOp::Pow => "^",
        BinOp::Range => "..",
        BinOp::Eq => " == ",
        BinOp::Ne => " != ",
        BinOp::Lt => " < ",
        BinOp::Le => " <= ",
        BinOp::Gt => " > ",
        BinOp::Ge => " >= ",
        BinOp::And => " && ",
        BinOp::Or => " || ",
    }
}
