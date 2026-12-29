//! Translation from the parsed AST into typed [`Term`]s.
//!
//! A [`Scope`] is the symbol table the translation resolves names against:
//! declared fields (Eulerian), fields and properties of bodies (Lagrangian),
//! material bindings such as `m.rho0`, and the `let` locals that a law
//! introduces. [`Scope::from_items`] builds it from a parsed module, so a
//! checker can translate any law of a file without hand-writing the table.
//!
//! Translation never panics: every construct it cannot type becomes a
//! [`Diagnostic`]. The AST keeps no spans (see `physis_syntax::ast`), so those
//! diagnostics carry an empty span and name the offending construct in their
//! message instead.

use std::collections::BTreeMap;

use physis_core::{Dimension, Quantity, Rational, Unit, parse_unit};
use physis_syntax::ast::{
    Argument, AssignOp, BinOp, Expr, Field, FieldType, Item, Law, Member, Population, Stmt,
    TypeRef, UnaryOp,
};

use crate::Diagnostic;
use crate::calculus::diagnostic;
use crate::calculus::term::{Form, Frame, Statics, Term};

/// A named quantity the translator can resolve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    /// The name, optionally qualified as `Body.member`.
    pub name: String,
    /// The declared or inferred type.
    pub statics: Statics,
}

/// One balance equation of a law, both sides translated.
#[derive(Debug, Clone, PartialEq)]
pub struct Equation {
    /// The left-hand side.
    pub lhs: Term,
    /// The right-hand side.
    pub rhs: Term,
}

/// The names a translation resolves against.
///
/// Construction is cheap and cloning is shallow enough to make a per-law
/// child scope ([`Scope::for_law`]) the natural way to handle parameters and
/// `let` locals.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    symbols: BTreeMap<String, Symbol>,
    owners: BTreeMap<String, BTreeMap<String, Expr>>,
    aliases: BTreeMap<String, String>,
}

impl Scope {
    /// An empty scope with no builtins.
    pub fn new() -> Scope {
        Scope::default()
    }

    /// A scope with the builtin quantities the examples rely on: the gravity
    /// vector `g`, the identity tensor `I`, an outward normal `n_out` and the
    /// position vector `x`.
    pub fn with_builtins() -> Scope {
        let mut scope = Scope::new();
        scope.define(
            "g",
            Statics::new(unit_dimension("m/s²"), Form::Edge, Some(Frame::Eulerian)),
        );
        scope.define(
            "I",
            Statics::new(Dimension::dimensionless(), Form::Symmetric2, None),
        );
        scope.define(
            "n_out",
            Statics::new(Dimension::dimensionless(), Form::Edge, None),
        );
        scope.define(
            "x",
            Statics::new(unit_dimension("m"), Form::Edge, Some(Frame::Eulerian)),
        );
        scope
    }

    /// A scope holding every field, body member and material of `items`.
    ///
    /// Declarations whose units or markers cannot be resolved are skipped;
    /// [`Scope::declare_items`] reports them instead of dropping them silently.
    pub fn from_items(items: &[Item]) -> Scope {
        let mut scope = Scope::with_builtins();
        let _ = scope.declare_items(items);
        scope
    }

    /// Declares one symbol.
    pub fn define(&mut self, name: impl Into<String>, statics: Statics) {
        let name = name.into();
        self.symbols.insert(name.clone(), Symbol { name, statics });
    }

    /// The symbol named `name`, if any.
    pub fn symbol(&self, name: &str) -> Option<&Symbol> {
        self.symbols.get(name)
    }

    /// Every symbol, in name order.
    pub fn symbols(&self) -> impl Iterator<Item = &Symbol> {
        self.symbols.values()
    }

    /// Declares every field, body member and material in `items`, returning a
    /// diagnostic for each declaration that cannot be typed.
    pub fn declare_items(&mut self, items: &[Item]) -> Vec<Diagnostic> {
        let mut diagnostics = Vec::new();
        for item in items {
            match item {
                Item::Field(field) => {
                    self.declare_field(None, field, Some(Frame::Eulerian), &mut diagnostics);
                }
                Item::Body(body) => {
                    let mut members = BTreeMap::new();
                    for entry in &body.entries {
                        match entry {
                            Member::Field(field) => self.declare_field(
                                Some(&body.name),
                                field,
                                Some(Frame::Lagrangian),
                                &mut diagnostics,
                            ),
                            Member::Property(binding) => {
                                members.insert(binding.name.clone(), binding.value.clone());
                            }
                        }
                    }
                    if body.ty.name == "RigidBody" {
                        // The rigid solver defaults both velocities to zero.
                        let angular = match members.get("shape") {
                            Some(Expr::Call { callee, .. })
                                if matches!(callee.as_ref(),
                                Expr::Ident(name) if name == "Circle2D") =>
                            {
                                Form::Point
                            }
                            _ => Form::Edge,
                        };
                        for (name, unit, form) in [
                            ("pos", "m", Form::Edge),
                            ("vel", "m/s", Form::Edge),
                            ("omega", "rad/s", angular),
                        ] {
                            let statics = match members.get(name) {
                                None if name != "pos" => {
                                    Statics::new(unit_dimension(unit), form, None)
                                }
                                // Bare position components are in metres. Components
                                // carrying their own units must be convertible.
                                Some(tuple @ Expr::Tuple(_)) => {
                                    let unit = physis_syntax::ast::Dimension::new(unit);
                                    let Ok(term) = self.translate_quantity(tuple, &unit) else {
                                        continue;
                                    };
                                    term.statics()
                                }
                                _ => continue,
                            };
                            self.define(format!("{}.{name}", body.name), statics);
                        }
                    }
                    self.owners.insert(body.name.clone(), members);
                }
                Item::Population(population) => {
                    self.declare_population(population, &mut diagnostics);
                }
                Item::Material(material) => {
                    let mut members = BTreeMap::new();
                    for binding in &material.entries {
                        members.insert(binding.name.clone(), binding.value.clone());
                        if let Some(statics) = literal_statics(&binding.value) {
                            let qualified = format!("{}.{}", material.name, binding.name);
                            self.symbols.insert(
                                qualified.clone(),
                                Symbol {
                                    name: qualified,
                                    statics,
                                },
                            );
                        }
                    }
                    self.owners.insert(material.name.clone(), members);
                }
                _ => {}
            }
        }
        diagnostics
    }

    fn declare_population(&mut self, population: &Population, diagnostics: &mut Vec<Diagnostic>) {
        let mut members = BTreeMap::new();
        for entry in &population.entries {
            match entry {
                Member::Field(field) => self.declare_field(
                    Some(&population.name),
                    field,
                    Some(Frame::Lagrangian),
                    diagnostics,
                ),
                Member::Property(binding) => {
                    members.insert(binding.name.clone(), binding.value.clone());
                }
            }
        }
        self.owners.insert(population.name.clone(), members);
    }

    fn declare_field(
        &mut self,
        owner: Option<&str>,
        field: &Field,
        frame: Option<Frame>,
        diagnostics: &mut Vec<Diagnostic>,
    ) {
        match field_statics(&field.ty, frame) {
            Ok(statics) => {
                self.define(field.name.clone(), statics);
                if let Some(owner) = owner {
                    let qualified = format!("{owner}.{}", field.name);
                    self.symbols.insert(
                        qualified.clone(),
                        Symbol {
                            name: qualified,
                            statics,
                        },
                    );
                }
            }
            Err(error) => diagnostics.push(error),
        }
    }

    /// A child scope for one law: material parameters become aliases and
    /// annotated `let` locals become symbols.
    pub fn for_law(&self, law: &Law) -> Scope {
        let mut scope = self.clone();
        for param in &law.params {
            scope
                .aliases
                .insert(param.name.clone(), param.ty.name.clone());
        }
        for stmt in &law.body {
            if let Stmt::Let {
                name, ty: Some(ty), ..
            } = stmt
                && let Ok(statics) = statics_from_type_ref(ty)
            {
                scope.define(name.clone(), statics);
            }
        }
        scope
    }

    /// Translates a single expression.
    pub fn translate(&self, expr: &Expr) -> Result<Term, Diagnostic> {
        self.translate_expr(expr, &mut Vec::new())
    }

    // Follow nonliteral properties with a per-expression expansion stack.
    // Resolve aliases before testing for cycles, and release each binding
    // after expansion so sibling expressions can use the same property.
    fn translate_expr(&self, expr: &Expr, active: &mut Vec<String>) -> Result<Term, Diagnostic> {
        match expr {
            Expr::Ident(name) => self.symbol_term(name),
            Expr::Number(text) => Ok(Term::number(parse_number(text)?)),
            Expr::Bool(_) => Err(diagnostic("a boolean has no physical dimension")),
            Expr::String(_) => Err(diagnostic("a string literal is not a term")),
            Expr::Tuple(items) => Ok(Term::vector(
                numeric_components(items, &Unit::dimensionless())?,
                Unit::dimensionless(),
            )),
            Expr::Quantity { value, unit } => self.translate_quantity(value, unit),
            Expr::Unary { op, expr } => match op {
                UnaryOp::Neg => Ok(self.translate_expr(expr, active)?.neg()),
                UnaryOp::Pos => self.translate_expr(expr, active),
                UnaryOp::Not => Err(diagnostic("`!` does not apply to a physical term")),
            },
            Expr::Binary { op, lhs, rhs } => self.translate_binary(*op, lhs, rhs, active),
            Expr::Call { callee, args } => self.translate_call(callee, args, active),
            Expr::Member { base, name } => self.translate_member(base, name, active),
            Expr::Restrict { base, surface } => {
                Ok(self.translate_expr(base, active)?.restrict(surface.clone()))
            }
            Expr::Grad(inner) => self.translate_expr(inner, active)?.grad(),
            Expr::GradOp => Ok(Term::grad_op()),
            Expr::Divergence(inner) => self.translate_expr(inner, active)?.divergence(),
            Expr::Curl(inner) => self.translate_expr(inner, active)?.curl(),
            Expr::Partial { var, expr } => {
                self.translate_expr(expr, active)?.try_partial(var.clone())
            }
            Expr::MaterialDerivative(inner) => {
                Ok(self.translate_expr(inner, active)?.material_derivative())
            }
            Expr::Integral {
                surface,
                integrand,
                measure,
            } => {
                let integrand = self.translate_expr(integrand, active)?;
                Ok(Term::integral(surface.clone(), integrand, measure.clone()))
            }
            Expr::Abs(inner) => Ok(self.translate_expr(inner, active)?.magnitude()),
            Expr::Where(_) => Err(diagnostic("a `where` guard has no physical value")),
        }
    }

    /// Translates every statement of a law.
    ///
    /// `let` bindings are checked against their annotations and become symbols;
    /// equations are returned. A statement that cannot be translated is
    /// reported, and the whole law fails if any diagnostic was raised.
    pub fn translate_law(&self, law: &Law) -> Result<Vec<Equation>, Vec<Diagnostic>> {
        let mut scope = self.for_law(law);
        let mut equations = Vec::new();
        let mut diagnostics = Vec::new();
        for stmt in &law.body {
            match stmt {
                Stmt::Let { name, ty, value } => match scope.translate(value) {
                    Ok(term) => {
                        if let Some(ty) = ty {
                            check_annotation(name, ty, &term, &mut diagnostics);
                        }
                        scope.define(name.clone(), term.statics());
                    }
                    Err(error) => diagnostics.push(error),
                },
                Stmt::Equation { lhs, rhs } => match (scope.translate(lhs), scope.translate(rhs)) {
                    (Ok(lhs), Ok(rhs)) => equations.push(Equation { lhs, rhs }),
                    (Ok(_), Err(error)) | (Err(error), _) => diagnostics.push(error),
                },
                Stmt::Assign { op, value, .. } => {
                    if let AssignOp::Set = op
                        && let Err(error) = scope.translate(value)
                    {
                        diagnostics.push(error);
                    }
                }
            }
        }
        if diagnostics.is_empty() {
            Ok(equations)
        } else {
            Err(diagnostics)
        }
    }

    fn symbol_term(&self, name: &str) -> Result<Term, Diagnostic> {
        match self.symbols.get(name) {
            Some(symbol) => Ok(Term::symbol(symbol.name.clone(), symbol.statics)),
            None => Err(diagnostic(format!(
                "unknown identifier `{name}`: not a declared field, material or `let` binding"
            ))),
        }
    }

    /// Field literals without a unit inherit the unit of the declaration.
    pub(crate) fn translate_initializer(
        &self,
        expr: &Expr,
        unit: Option<&physis_syntax::ast::Dimension>,
    ) -> Result<Term, Diagnostic> {
        match (expr, unit) {
            (Expr::Number(_) | Expr::Tuple(_), Some(unit)) => self.translate_quantity(expr, unit),
            (
                Expr::Unary {
                    op: UnaryOp::Neg,
                    expr,
                },
                _,
            ) => Ok(self.translate_initializer(expr, unit)?.neg()),
            (
                Expr::Unary {
                    op: UnaryOp::Pos,
                    expr,
                },
                _,
            ) => self.translate_initializer(expr, unit),
            _ => self.translate(expr),
        }
    }

    fn translate_quantity(
        &self,
        value: &Expr,
        unit: &physis_syntax::ast::Dimension,
    ) -> Result<Term, Diagnostic> {
        let unit = parse_unit(&unit.text)
            .map_err(|error| diagnostic(format!("unknown unit `{}`: {error}", unit.text)))?;
        match value {
            Expr::Number(text) => Ok(Term::constant(Quantity::new(parse_number(text)?, unit))),
            Expr::Tuple(items) => Ok(Term::vector(numeric_components(items, &unit)?, unit)),
            _ => Err(diagnostic(
                "a unit literal can only scale a number or a tuple of numbers",
            )),
        }
    }

    fn translate_binary(
        &self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        active: &mut Vec<String>,
    ) -> Result<Term, Diagnostic> {
        let mut translate = |expr: &Expr| self.translate_expr(expr, active);
        if let BinOp::Pow = op
            && let Expr::Ident(word) = rhs
            && word == "T"
        {
            return translate(lhs)?.transpose();
        }
        match op {
            BinOp::Add => translate(lhs)?.add(translate(rhs)?),
            BinOp::Sub => translate(lhs)?.sub(translate(rhs)?),
            BinOp::Mul => translate(lhs)?.mul(translate(rhs)?),
            BinOp::Div => translate(lhs)?.div(translate(rhs)?),
            BinOp::Dot => translate(lhs)?.dot(translate(rhs)?),
            BinOp::Cross => translate(lhs)?.cross(translate(rhs)?),
            BinOp::Pow => {
                let exponent = rational_exponent(rhs).ok_or_else(|| {
                    diagnostic("a power must have a numeric exponent or be a transpose `^T`")
                })?;
                translate(lhs)?.pow(exponent)
            }
            other => Err(diagnostic(format!(
                "operator `{}` does not produce a symbolic term",
                binop_name(other)
            ))),
        }
    }

    fn translate_call(
        &self,
        callee: &Expr,
        args: &[Argument],
        active: &mut Vec<String>,
    ) -> Result<Term, Diagnostic> {
        let Expr::Ident(name) = callee else {
            return Err(diagnostic("only named functions can be applied to terms"));
        };
        let mut positional = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Argument::Positional(expr) => positional.push(self.translate_expr(expr, active)?),
                Argument::Named { name: argument, .. } => {
                    return Err(diagnostic(format!(
                        "named argument `{argument}` is not supported by `{name}`"
                    )));
                }
            }
        }
        match name.as_str() {
            "grad" => expect_args(name, positional, 1)?.grad(),
            "div" => expect_args(name, positional, 1)?.divergence(),
            "curl" => expect_args(name, positional, 1)?.curl(),
            "dot" => binary_call(name, positional, Term::dot),
            "cross" => binary_call(name, positional, Term::cross),
            "abs" => Ok(expect_args(name, positional, 1)?.magnitude()),
            "sqrt" => Ok(expect_args(name, positional, 1)?.pow(half())?),
            "transpose" => expect_args(name, positional, 1)?.transpose(),
            other => Term::apply(other, positional),
        }
    }

    fn translate_member(
        &self,
        base: &Expr,
        name: &str,
        active: &mut Vec<String>,
    ) -> Result<Term, Diagnostic> {
        let Some(path) = dotted_name(base) else {
            return Err(diagnostic(
                "member access must start from a material or body name",
            ));
        };
        let dotted = format!("{path}.{name}");
        if let Some(symbol) = self.symbols.get(&dotted) {
            return Ok(Term::symbol(symbol.name.clone(), symbol.statics));
        }
        let owner = self
            .aliases
            .get(&path)
            .map(String::as_str)
            .unwrap_or(path.as_str());
        let qualified = format!("{owner}.{name}");
        if let Some(symbol) = self.symbols.get(&qualified) {
            return Ok(Term::symbol(symbol.name.clone(), symbol.statics));
        }
        match self.owners.get(owner) {
            Some(members) => match members.get(name) {
                Some(value) => {
                    if active.contains(&qualified) {
                        return Err(diagnostic(format!(
                            "cyclic property reference to `{qualified}`"
                        )));
                    }
                    active.push(qualified);
                    let result = self.translate_expr(value, active);
                    active.pop();
                    result
                }
                None => Err(diagnostic(format!("`{owner}` has no member `{name}`"))),
            },
            None => Err(diagnostic(format!(
                "`{path}` is not a declared material or body, so `{dotted}` cannot be resolved"
            ))),
        }
    }
}

fn expect_args(name: &str, mut args: Vec<Term>, expected: usize) -> Result<Term, Diagnostic> {
    if args.len() != expected {
        return Err(diagnostic(format!(
            "`{name}` takes exactly {expected} argument(s), found {}",
            args.len()
        )));
    }
    args.pop()
        .ok_or_else(|| diagnostic(format!("`{name}` takes exactly {expected} argument(s)")))
}

fn binary_call(
    name: &str,
    args: Vec<Term>,
    apply: impl FnOnce(Term, Term) -> Result<Term, Diagnostic>,
) -> Result<Term, Diagnostic> {
    if args.len() != 2 {
        return Err(diagnostic(format!(
            "`{name}` takes exactly 2 arguments, found {}",
            args.len()
        )));
    }
    let mut iter = args.into_iter();
    match (iter.next(), iter.next()) {
        (Some(lhs), Some(rhs)) => apply(lhs, rhs),
        _ => Err(diagnostic(format!("`{name}` takes exactly 2 arguments"))),
    }
}

fn half() -> Rational {
    Rational::new(1, 2).unwrap_or_else(Rational::one)
}

/// The type of a material constant written as a literal.
///
/// Material parameters stay symbolic (so `∇·(m.k * ∇T)` keeps its shape) but
/// carry the dimension their literal declares.
fn literal_statics(expr: &Expr) -> Option<Statics> {
    match expr {
        Expr::Number(_) => Some(Statics::new(Dimension::dimensionless(), Form::Point, None)),
        Expr::Tuple(_) => Some(Statics::new(Dimension::dimensionless(), Form::Edge, None)),
        Expr::Quantity { value, unit } => {
            let unit = parse_unit(&unit.text).ok()?;
            let form = match value.as_ref() {
                Expr::Tuple(_) => Form::Edge,
                Expr::Number(_) => Form::Point,
                _ => return None,
            };
            Some(Statics::new(*unit.dimension(), form, None))
        }
        _ => None,
    }
}

fn parse_number(text: &str) -> Result<f64, Diagnostic> {
    text.parse::<f64>()
        .map_err(|_| diagnostic(format!("`{text}` is not a numeric literal")))
}

fn numeric_components(items: &[Expr], unit: &Unit) -> Result<Vec<f64>, Diagnostic> {
    fn component(expr: &Expr, unit: &Unit) -> Result<f64, Diagnostic> {
        match expr {
            Expr::Number(text) => parse_number(text),
            Expr::Unary {
                op: UnaryOp::Neg,
                expr,
            } => Ok(-component(expr, unit)?),
            Expr::Unary {
                op: UnaryOp::Pos,
                expr,
            } => component(expr, unit),
            Expr::Quantity {
                value,
                unit: source,
            } => {
                let source = parse_unit(&source.text)
                    .map_err(|error| diagnostic(format!("invalid component unit: {error}")))?;
                Quantity::new(component(value, &source)?, source)
                    .to_unit(unit)
                    .map(|value| value.value())
                    .map_err(|error| diagnostic(format!("incompatible vector component: {error}")))
            }
            _ => Err(diagnostic(
                "a vector literal may only contain numeric components",
            )),
        }
    }
    items.iter().map(|item| component(item, unit)).collect()
}

fn rational_exponent(expr: &Expr) -> Option<Rational> {
    match expr {
        Expr::Number(text) => text.parse::<i64>().ok().and_then(|n| Rational::new(n, 1)),
        Expr::Binary {
            op: BinOp::Div,
            lhs,
            rhs,
        } => {
            let Expr::Number(numerator) = lhs.as_ref() else {
                return None;
            };
            let Expr::Number(denominator) = rhs.as_ref() else {
                return None;
            };
            let numerator = numerator.parse::<i64>().ok()?;
            let denominator = denominator.parse::<i64>().ok()?;
            Rational::new(numerator, denominator)
        }
        _ => None,
    }
}

fn dotted_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Ident(name) => Some(name.clone()),
        Expr::Member { base, name } => Some(format!("{}.{}", dotted_name(base)?, name)),
        _ => None,
    }
}

fn unit_dimension(text: &str) -> Dimension {
    parse_unit(text)
        .map(|unit| *unit.dimension())
        .unwrap_or_else(|_| Dimension::dimensionless())
}

/// The type of a declared field.
///
/// The scalar/vector/tensor type names decide the algebraic form: a `Scalar`
/// magnitude is a 0-form (`Point`) sampled per cell, a `Vector` is a 1-form
/// (`Edge`) and a `Flux` is a 2-form (`Face`). The `@Cell` marker therefore
/// says where the value is stored discretely and does not turn a temperature
/// into a 3-form: the blueprint's laws differentiate `T` and add `p` as
/// ordinary scalars. Markers only decide the form for type names this table
/// does not know.
fn field_statics(ty: &FieldType, frame: Option<Frame>) -> Result<Statics, Diagnostic> {
    let dimension = match &ty.unit {
        Some(unit) => *parse_unit(&unit.text)
            .map_err(|error| diagnostic(format!("unknown unit `{}`: {error}", unit.text)))?
            .dimension(),
        None => Dimension::dimensionless(),
    };
    let form = Form::from_name(&ty.name)
        .or_else(|| ty.marker.as_deref().and_then(Form::from_name))
        .ok_or_else(|| {
            diagnostic(format!(
                "cannot determine the topological form of field type `{ty_name}` (marker {marker:?})",
                ty_name = ty.name,
                marker = ty.marker
            ))
        })?;
    Ok(Statics::new(dimension, form, frame))
}

fn statics_from_type_ref(ty: &TypeRef) -> Result<Statics, Diagnostic> {
    let dimension = match &ty.arg {
        Some(text) => *parse_unit(text)
            .map_err(|error| diagnostic(format!("unknown unit `{text}`: {error}")))?
            .dimension(),
        None => Dimension::dimensionless(),
    };
    let form = Form::from_name(&ty.name).ok_or_else(|| {
        diagnostic(format!(
            "cannot determine the topological form of type `{name}`",
            name = ty.name
        ))
    })?;
    Ok(Statics::new(dimension, form, None))
}

fn check_annotation(name: &str, ty: &TypeRef, term: &Term, diagnostics: &mut Vec<Diagnostic>) {
    let Ok(declared) = statics_from_type_ref(ty) else {
        return;
    };
    if declared.form != term.form() {
        diagnostics.push(diagnostic(format!(
            "`{name}` is declared as a {} but its value is a {}",
            declared.form,
            term.form()
        )));
    } else if declared.dimension != term.dimension() {
        diagnostics.push(diagnostic(format!(
            "`{name}` is declared with dimension `{}` but its value has `{}`",
            declared.dimension,
            term.dimension()
        )));
    }
}

fn binop_name(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Dot => "·",
        BinOp::Cross => "×",
        BinOp::Pow => "^",
        BinOp::Range => "..",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::And => "&&",
        BinOp::Or => "||",
    }
}

#[cfg(test)]
mod tests {
    use super::{Scope, statics_from_type_ref};
    use physis_core::parse_unit;
    use physis_syntax::ast::{BinOp, Expr, TypeRef};
    use physis_syntax::{ast::Dimension, parse};

    fn scope() -> Scope {
        let items = parse("field T : Scalar<K> @Cell over Tank = 293.15<K>").unwrap();
        Scope::from_items(&items)
    }

    #[test]
    fn fields_are_eulerian_and_typed() {
        let scope = scope();
        let symbol = scope.symbol("T").expect("declared field");
        assert_eq!(symbol.statics.form.to_string(), "Point");
        assert_eq!(
            symbol.statics.dimension,
            *parse_unit("K").unwrap().dimension()
        );
    }

    #[test]
    fn undimensioned_calls_are_diagnostics() {
        let call = Expr::Call {
            callee: Box::new(Expr::Ident("mystery".to_string())),
            args: vec![],
        };
        let error = scope().translate(&call).expect_err("unknown function");
        assert!(error.message.contains("mystery"));
    }

    #[test]
    fn comparisons_are_not_terms() {
        let expr = Expr::Binary {
            op: BinOp::Lt,
            lhs: Box::new(Expr::Ident("T".to_string())),
            rhs: Box::new(Expr::Number("1".to_string())),
        };
        let error = scope().translate(&expr).expect_err("comparison");
        assert!(error.message.contains('<'));
    }

    #[test]
    fn type_refs_resolve_dimensions() {
        let ty = TypeRef {
            name: "Scalar".to_string(),
            arg: Some("K".to_string()),
        };
        let statics = statics_from_type_ref(&ty).expect("scalar type");
        assert_eq!(statics.dimension, *parse_unit("K").unwrap().dimension());
        assert!(statics.frame.is_none());
    }

    #[test]
    fn quantities_require_a_numeric_value() {
        let expr = Expr::Quantity {
            value: Box::new(Expr::Ident("T".to_string())),
            unit: Dimension::new("K"),
        };
        assert!(scope().translate(&expr).is_err());
    }
}
