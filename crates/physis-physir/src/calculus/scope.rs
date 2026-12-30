//! Translation from the parsed AST into typed [`Term`]s.
//!
//! A [`Scope`] is the symbol table the translation resolves names against:
//! declared fields (Eulerian), fields and properties of bodies (Lagrangian),
//! material bindings such as `m.rho0`, and the `let` locals that a law
//! introduces. [`Scope::from_items`] builds it from a parsed module, so a
//! checker can translate any law of a file without hand-writing the table.
//!
//! Translation never panics: every construct it cannot type becomes a
//! [`Diagnostic`] anchored at the smallest offending expression; callers fill
//! the enclosing statement or field declaration when no expression span is set.

use std::collections::{BTreeMap, BTreeSet};

use physis_core::{Dimension, Quantity, Rational, Unit, parse_unit};
use physis_syntax::ast::{
    Argument, BinOp, Expr, ExprKind, Field, FieldType, Function, Item, Law, Member, Population,
    Stmt, TypeRef, UnaryOp,
};

use crate::Diagnostic;
use crate::calculus::diagnostic;
use crate::calculus::term::{FieldFormError, Form, Frame, Statics, Term, field_form};

/// A named quantity the translator can resolve.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Symbol {
    /// The name, optionally qualified as `Body.member`.
    pub name: String,
    /// The declared or inferred type.
    pub statics: Statics,
}

/// A named member of a material or body that is not a typed literal, kept as
/// the expression to translate and an optional constitutive frame.
#[derive(Debug, Clone)]
struct OwnerMember {
    value: Expr,
    frame: Option<Frame>,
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
    shadowed: BTreeMap<String, Option<Symbol>>,
    owners: BTreeMap<String, BTreeMap<String, OwnerMember>>,
    aliases: BTreeMap<String, String>,
    functions: BTreeMap<String, Function>,
    disabled_functions: BTreeSet<String>,
    resolving_members: BTreeSet<String>,
}

impl Scope {
    /// An empty scope with no builtins.
    pub fn new() -> Scope {
        Scope::default()
    }

    /// A scope with the builtin quantities the examples rely on: the gravity
    /// vector `g`, the identity tensor `I`, an outward normal `n_out` and the
    /// position vector `x`. The scalar time `t` is measured in seconds.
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
        scope.define("t", Statics::new(unit_dimension("s"), Form::Point, None));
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

    /// Bind a local without losing any module declaration it shadows.
    pub(crate) fn define_local(&mut self, name: String, statics: Statics) {
        let previous = self.symbols.insert(
            name.clone(),
            Symbol {
                name: name.clone(),
                statics,
            },
        );
        self.shadowed.entry(name).or_insert(previous);
    }

    /// Function bodies and material expressions are defined at module scope.
    /// Keep recursion guards active, but never capture a caller's locals.
    fn module_scope(&self) -> Self {
        let mut scope = self.clone();
        scope.aliases.clear();
        for (name, previous) in std::mem::take(&mut scope.shadowed) {
            if let Some(symbol) = previous {
                scope.symbols.insert(name, symbol);
            } else {
                scope.symbols.remove(&name);
            }
        }
        scope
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
                    let frame = field_frame(field, Frame::Eulerian);
                    self.declare_field(None, field, frame, &mut diagnostics);
                }
                Item::Body(body) => {
                    let mut members = BTreeMap::new();
                    for entry in &body.entries {
                        match entry {
                            Member::Field(field) => {
                                let frame = field_frame(field, Frame::Lagrangian);
                                self.declare_field(
                                    Some(&body.name),
                                    field,
                                    frame,
                                    &mut diagnostics,
                                );
                            }
                            Member::Property(binding) => {
                                members.insert(
                                    binding.name.clone(),
                                    OwnerMember {
                                        value: binding.value.clone(),
                                        frame: None,
                                    },
                                );
                            }
                        }
                    }
                    self.owners.insert(body.name.clone(), members);
                    if body.ty.name == "RigidBody" {
                        self.declare_body_defaults(&body.name);
                    }
                }
                Item::Population(population) => {
                    self.declare_population(population, &mut diagnostics);
                }
                Item::Material(material) => {
                    let mut members = BTreeMap::new();
                    for binding in &material.entries {
                        let frame = binding.frame.map(Frame::from);
                        members.insert(
                            binding.name.clone(),
                            OwnerMember {
                                value: binding.value.clone(),
                                frame,
                            },
                        );
                        if let Some(statics) = literal_statics(&binding.value, frame) {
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
                    for phase in &material.phases {
                        let mut phase_members = BTreeMap::new();
                        for binding in &phase.entries {
                            let frame = binding.frame.map(Frame::from);
                            phase_members.insert(
                                binding.name.clone(),
                                OwnerMember {
                                    value: binding.value.clone(),
                                    frame,
                                },
                            );
                            if let Some(statics) = literal_statics(&binding.value, frame) {
                                let qualified =
                                    format!("{}.{}.{}", material.name, phase.name, binding.name);
                                self.symbols.insert(
                                    qualified.clone(),
                                    Symbol {
                                        name: qualified,
                                        statics,
                                    },
                                );
                            }
                        }
                        self.owners
                            .insert(format!("{}.{}", material.name, phase.name), phase_members);
                    }
                }
                Item::Function(function) => {
                    self.functions
                        .insert(function.name.clone(), function.clone());
                }
                _ => {}
            }
        }
        diagnostics
    }

    /// Rigid bodies default to rest. Interface equations can read their
    /// motion and update the external loads even without explicit bindings.
    fn declare_body_defaults(&mut self, owner: &str) {
        for (name, unit, form) in [
            ("vel", "m/s", Form::Edge),
            ("omega", "1/s", Form::Point),
            ("ext_force", "N", Form::Edge),
            ("ext_torque", "N*m", Form::Point),
        ] {
            if self
                .owners
                .get(owner)
                .is_some_and(|members| members.contains_key(name))
            {
                continue;
            }
            let qualified = format!("{owner}.{name}");
            if self.symbols.contains_key(&qualified) {
                continue;
            }
            self.symbols.insert(
                qualified.clone(),
                Symbol {
                    name: qualified,
                    statics: Statics::new(unit_dimension(unit), form, None),
                },
            );
        }
    }

    fn declare_population(&mut self, population: &Population, diagnostics: &mut Vec<Diagnostic>) {
        let mut members = BTreeMap::new();
        for entry in &population.entries {
            match entry {
                Member::Field(field) => {
                    let frame = field_frame(field, Frame::Lagrangian);
                    self.declare_field(Some(&population.name), field, frame, diagnostics);
                }
                Member::Property(binding) => {
                    members.insert(
                        binding.name.clone(),
                        OwnerMember {
                            value: binding.value.clone(),
                            frame: None,
                        },
                    );
                }
            }
        }
        self.owners.insert(population.name.clone(), members);
    }

    fn declare_field(
        &mut self,
        owner: Option<&str>,
        field: &Field,
        frame: Frame,
        diagnostics: &mut Vec<Diagnostic>,
    ) {
        if field.ty.reaction.is_some() {
            return;
        }
        match field_statics(&field.ty, Some(frame)) {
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
            Err(mut error) => {
                if error.span.start == error.span.end {
                    error.span = field.span;
                }
                diagnostics.push(error);
            }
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
        scope
    }

    /// Translates a single expression.
    pub fn translate(&self, expr: &Expr) -> Result<Term, Diagnostic> {
        self.translate_node(expr).map_err(|mut found| {
            if found.span.start == found.span.end {
                found.span = expr.span;
            }
            found
        })
    }

    fn translate_node(&self, expr: &Expr) -> Result<Term, Diagnostic> {
        match &expr.kind {
            ExprKind::Ident(name) => self.symbol_term(name),
            ExprKind::Number(text) => Ok(Term::number(parse_number(text)?)),
            ExprKind::Bool(_) => Err(diagnostic("a boolean has no physical dimension")),
            ExprKind::String(_) => Err(diagnostic("a string literal is not a term")),
            ExprKind::InterpolatedString(_) => {
                Err(diagnostic("an interpolated string is not a term"))
            }
            ExprKind::Tuple(items) => Ok(Term::vector(
                numeric_components(items)?,
                Unit::dimensionless(),
            )),
            ExprKind::Quantity { value, unit } => self.translate_quantity(value, unit),
            ExprKind::Unary { op, expr } => match op {
                UnaryOp::Neg => Ok(self.translate(expr)?.neg()),
                UnaryOp::Pos => self.translate(expr),
                UnaryOp::Not => Err(diagnostic("`!` does not apply to a physical term")),
            },
            ExprKind::Binary { op, lhs, rhs } => self.translate_binary(*op, lhs, rhs),
            ExprKind::Call { callee, args } => self.translate_call(callee, args),
            ExprKind::Member { base, name } => self.translate_member(base, name),
            ExprKind::Index { base, index } => self.translate_index(base, index),
            ExprKind::Restrict { base, surface } => {
                Ok(self.translate(base)?.restrict(surface.clone()))
            }
            ExprKind::Grad(inner) => self.translate(inner)?.grad(),
            ExprKind::GradOp => Ok(Term::grad_op()),
            ExprKind::Divergence(inner) => self.translate(inner)?.divergence(),
            ExprKind::Curl(inner) => self.translate(inner)?.curl(),
            ExprKind::Partial { var, expr } => match var.as_str() {
                "t" | "x" | "y" | "z" => Ok(self.translate(expr)?.partial(var.clone())),
                _ => Err(diagnostic(format!(
                    "unsupported derivative variable `{var}`"
                ))),
            },
            ExprKind::MaterialDerivative(inner) => Ok(self.translate(inner)?.material_derivative()),
            ExprKind::FrameConversion { target, expr } => {
                Ok(self.translate(expr)?.convert_frame(Frame::from(*target)))
            }
            ExprKind::Integral {
                surface,
                integrand,
                measure,
            } => {
                let integrand = self.translate(integrand)?;
                Ok(Term::integral(surface.clone(), integrand, measure.clone()))
            }
            ExprKind::Abs(inner) => Ok(self.translate(inner)?.magnitude()),
            ExprKind::Where(_) => Err(diagnostic("a `where` guard has no physical value")),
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
            let before = diagnostics.len();
            match stmt {
                Stmt::Let {
                    name, ty, value, ..
                } => match scope.translate(value) {
                    Ok(term) => {
                        if let Some(ty) = ty {
                            check_annotation(name, ty, &term, &mut diagnostics);
                        }
                        scope.define_local(name.clone(), term.statics());
                    }
                    Err(error) => diagnostics.push(error),
                },
                Stmt::Equation { lhs, rhs, .. } => {
                    match (scope.translate(lhs), scope.translate(rhs)) {
                        (Ok(lhs), Ok(rhs)) => equations.push(Equation { lhs, rhs }),
                        (Ok(_), Err(error)) | (Err(error), _) => diagnostics.push(error),
                    }
                }
                Stmt::Assign { target, value, .. } => {
                    match (scope.translate(target), scope.translate(value)) {
                        (Ok(target_term), Ok(value_term)) => {
                            if target_term.dimension() != value_term.dimension() {
                                let target_name =
                                    dotted_name(target).unwrap_or_else(|| target_term.to_string());
                                diagnostics.push(diagnostic(format!(
                                    "assignment to `{target_name}` has dimension `{}` but the value has `{}`",
                                    target_term.dimension(),
                                    value_term.dimension()
                                )));
                            }
                        }
                        (Err(error), _) | (_, Err(error)) => diagnostics.push(error),
                    }
                }
            }
            for diagnostic in &mut diagnostics[before..] {
                if diagnostic.span.start == diagnostic.span.end {
                    diagnostic.span = stmt.span();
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

    fn translate_quantity(
        &self,
        value: &Expr,
        unit: &physis_syntax::ast::Dimension,
    ) -> Result<Term, Diagnostic> {
        let unit = parse_unit(&unit.text)
            .map_err(|error| diagnostic(format!("unknown unit `{}`: {error}", unit.text)))?;
        match &value.kind {
            ExprKind::Number(text) => Ok(Term::constant(Quantity::new(parse_number(text)?, unit))),
            ExprKind::Tuple(items) => Ok(Term::vector(numeric_components(items)?, unit)),
            _ => Err(diagnostic(
                "a unit literal can only scale a number or a tuple of numbers",
            )),
        }
    }

    fn translate_binary(&self, op: BinOp, lhs: &Expr, rhs: &Expr) -> Result<Term, Diagnostic> {
        if let BinOp::Pow = op
            && let ExprKind::Ident(word) = &rhs.kind
            && word == "T"
        {
            return self.translate(lhs)?.transpose();
        }
        match op {
            BinOp::Add => self.translate(lhs)?.add(self.translate(rhs)?),
            BinOp::Sub => self.translate(lhs)?.sub(self.translate(rhs)?),
            BinOp::Mul => self.translate(lhs)?.mul(self.translate(rhs)?),
            BinOp::Div => self.translate(lhs)?.div(self.translate(rhs)?),
            BinOp::Mod => self.translate(lhs)?.modulo(self.translate(rhs)?),
            BinOp::Dot => self.translate(lhs)?.dot(self.translate(rhs)?),
            BinOp::Cross => self.translate(lhs)?.cross(self.translate(rhs)?),
            BinOp::Pow => {
                let exponent = rational_exponent(rhs).ok_or_else(|| {
                    diagnostic("a power must have a numeric exponent or be a transpose `^T`")
                })?;
                self.translate(lhs)?.pow(exponent)
            }
            other => Err(diagnostic(format!(
                "operator `{}` does not produce a symbolic term",
                binop_name(other)
            ))),
        }
    }

    fn translate_call(&self, callee: &Expr, args: &[Argument]) -> Result<Term, Diagnostic> {
        let ExprKind::Ident(name) = &callee.kind else {
            return Err(diagnostic("only named functions can be applied to terms"));
        };
        if name == "flux"
            && !matches!(
                args,
                [Argument::Positional(Expr {
                    kind: ExprKind::Ident(_) | ExprKind::Member { .. },
                    ..
                })]
            )
        {
            return Err(diagnostic("flux requires one field reference"));
        }
        let mut positional = Vec::with_capacity(args.len());
        for arg in args {
            match arg {
                Argument::Positional(expr) => positional.push(self.translate(expr)?),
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
            "eulerian" => Ok(expect_args(name, positional, 1)?.convert_frame(Frame::Eulerian)),
            "lagrangian" => Ok(expect_args(name, positional, 1)?.convert_frame(Frame::Lagrangian)),
            other => match self.functions.get(other) {
                Some(function) => self.translate_function(function, positional),
                None => Term::apply(other, positional),
            },
        }
    }

    /// Translates a call to a user-defined function by binding its parameters
    /// to the arguments and translating the body.
    ///
    /// Annotated parameters are checked against the argument's dimension and
    /// form; an unannotated parameter takes the argument's statics.
    fn translate_function(&self, function: &Function, args: Vec<Term>) -> Result<Term, Diagnostic> {
        if self.disabled_functions.contains(&function.name) {
            return Err(diagnostic(format!(
                "recursive call to `{}` is not supported",
                function.name
            )));
        }
        if args.len() != function.params.len() {
            return Err(diagnostic(format!(
                "`{}` takes {} argument(s), found {}",
                function.name,
                function.params.len(),
                args.len()
            )));
        }
        let mut scope = self.module_scope();
        scope.disabled_functions.insert(function.name.clone());
        for (param, arg) in function.params.iter().zip(args) {
            let statics = match &param.ty {
                Some(ty) => {
                    let expected = statics_from_type_ref(ty).map_err(|error| {
                        diagnostic(format!(
                            "`{}` parameter `{}`: {}",
                            function.name, param.name, error.message
                        ))
                    })?;
                    if arg.dimension() != expected.dimension {
                        return Err(diagnostic(format!(
                            "argument `{}` of `{}` has dimension `{}` but parameter `{}` expects `{}`",
                            arg,
                            function.name,
                            arg.dimension(),
                            param.name,
                            expected.dimension
                        )));
                    }
                    if arg.form() != expected.form {
                        return Err(diagnostic(format!(
                            "argument `{}` of `{}` is a {} but parameter `{}` expects a {}",
                            arg,
                            function.name,
                            arg.form(),
                            param.name,
                            expected.form
                        )));
                    }
                    Statics::new(expected.dimension, expected.form, arg.frame())
                }
                None => Statics::new(arg.dimension(), arg.form(), arg.frame()),
            };
            scope.define_local(param.name.clone(), statics);
        }
        scope.translate(&function.body)
    }

    fn translate_member(&self, base: &Expr, name: &str) -> Result<Term, Diagnostic> {
        let Some(path) = dotted_name(base) else {
            return Err(diagnostic(
                "member access must start from a material or body name",
            ));
        };
        let dotted = format!("{path}.{name}");
        if let Some(symbol) = self.symbols.get(&dotted) {
            return Ok(Term::symbol(symbol.name.clone(), symbol.statics));
        }
        let owner = self.resolve_owner(&path);
        let qualified = format!("{owner}.{name}");
        if let Some(symbol) = self.symbols.get(&qualified) {
            return Ok(Term::symbol(symbol.name.clone(), symbol.statics));
        }
        match self.owners.get(&owner) {
            Some(members) => match members.get(name) {
                Some(member) => {
                    if self.resolving_members.contains(&qualified) {
                        return Err(diagnostic(format!(
                            "recursive member reference to `{qualified}` is not supported"
                        )));
                    }
                    let mut scope = self.module_scope();
                    scope.resolving_members.insert(qualified.clone());
                    let term = scope.translate(&member.value)?;
                    Ok(match member.frame {
                        Some(frame) => Term::symbol(
                            qualified,
                            Statics::new(term.dimension(), term.form(), Some(frame)),
                        ),
                        None => term,
                    })
                }
                None => Err(diagnostic(format!("`{owner}` has no member `{name}`"))),
            },
            None => Err(diagnostic(format!(
                "`{path}` is not a declared material or body, so `{dotted}` cannot be resolved"
            ))),
        }
    }

    fn resolve_owner(&self, path: &str) -> String {
        if let Some(owner) = self.aliases.get(path) {
            return owner.clone();
        }
        if let Some((head, rest)) = path.split_once('.')
            && let Some(owner) = self.aliases.get(head)
        {
            return format!("{owner}.{rest}");
        }
        path.to_string()
    }

    fn translate_index(&self, base: &Expr, index: &Expr) -> Result<Term, Diagnostic> {
        let base_term = self.translate(base)?;
        let index_term = self.translate(index)?;
        let indexed = base_term.index(index_term)?;
        if !is_integer_literal(index) {
            return Err(diagnostic(
                "an index must be a dimensionless integer literal",
            ));
        }
        Ok(indexed)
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
/// carry the dimension their literal declares and any frame the binding
/// declares.
fn literal_statics(expr: &Expr, frame: Option<Frame>) -> Option<Statics> {
    match &expr.kind {
        ExprKind::Number(_) => Some(Statics::new(Dimension::dimensionless(), Form::Point, frame)),
        // Only literal components may share the tuple's unit. A component
        // expression must not silently lose its own dimension here.
        ExprKind::Tuple(items) if numeric_components(items).is_ok() => {
            Some(Statics::new(Dimension::dimensionless(), Form::Edge, frame))
        }
        ExprKind::Quantity { value, unit } => {
            let unit = parse_unit(&unit.text).ok()?;
            let form = match &value.kind {
                ExprKind::Tuple(items) if numeric_components(items).is_ok() => Form::Edge,
                ExprKind::Number(_) => Form::Point,
                _ => return None,
            };
            Some(Statics::new(*unit.dimension(), form, frame))
        }
        _ => None,
    }
}

fn parse_number(text: &str) -> Result<f64, Diagnostic> {
    text.parse::<f64>()
        .map_err(|_| diagnostic(format!("`{text}` is not a numeric literal")))
}

/// Whether `expr` is a literal integer (optionally negated or prefixed with
/// `+`). The language has no integer type, so this is the only statically
/// known integer index.
fn is_integer_literal(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Number(text) => text
            .parse::<f64>()
            .is_ok_and(|value| value.is_finite() && value.fract() == 0.0),
        ExprKind::Unary {
            op: UnaryOp::Neg | UnaryOp::Pos,
            expr,
        } => is_integer_literal(expr),
        _ => false,
    }
}

fn numeric_components(items: &[Expr]) -> Result<Vec<f64>, Diagnostic> {
    items
        .iter()
        .map(|item| match &item.kind {
            ExprKind::Number(text) => parse_number(text),
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr,
            } => match &expr.kind {
                ExprKind::Number(text) => Ok(-parse_number(text)?),
                _ => Err(diagnostic(
                    "a vector literal may only contain numeric components",
                )),
            },
            _ => Err(diagnostic(
                "a vector literal may only contain numeric components",
            )),
        })
        .collect()
}

/// Powers of dimensional quantities require exact exponents. Keep decimal
/// literals rational, so e.g. a square root expressed as `^0.5` and `^(1/2)`
/// gives the same type in fields, laws and material properties.
pub(crate) fn rational_exponent(expr: &Expr) -> Option<Rational> {
    match &expr.kind {
        ExprKind::Number(text) => {
            if let Some((whole, fraction)) = text.split_once('.') {
                let fraction = fraction.trim_end_matches('0');
                let denominator = 10_i64.checked_pow(fraction.len().try_into().ok()?)?;
                Rational::new(format!("{whole}{fraction}").parse().ok()?, denominator)
            } else {
                Some(Rational::integer(text.parse().ok()?))
            }
        }
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => rational_exponent(expr)?.neg(),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => rational_exponent(expr),
        ExprKind::Binary {
            op: BinOp::Div,
            lhs,
            rhs,
        } => rational_exponent(lhs)?.div(rational_exponent(rhs)?),
        _ => None,
    }
}

fn dotted_name(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(name) => Some(name.clone()),
        ExprKind::Member { base, name } => Some(format!("{}.{}", dotted_name(base)?, name)),
        _ => None,
    }
}

fn unit_dimension(text: &str) -> Dimension {
    parse_unit(text)
        .map(|unit| *unit.dimension())
        .unwrap_or_else(|_| Dimension::dimensionless())
}

/// The effective frame of a field: an explicit `[frame: …]` attribute wins,
/// otherwise the frame inferred from its declaration site.
fn field_frame(field: &Field, inferred: Frame) -> Frame {
    field.frame.map(Frame::from).unwrap_or(inferred)
}

/// The type of a declared field.
///
/// The `@` marker is the primary topological form (`@Cell` is a 3-form, `@Face`
/// a 2-form, `@Edge` a 1-form and `@Point`/`@Vertex`/`@Node` a 0-form) and is
/// cross-checked against a known type name. The cell-centred scalar
/// `Scalar @Cell` stays a 0-form in laws because a scalar sampled at cells has
/// no flux of its own; the declaration check reports a contradictory pair such
/// as `Scalar @Edge`.
fn field_statics(ty: &FieldType, frame: Option<Frame>) -> Result<Statics, Diagnostic> {
    let dimension = match &ty.unit {
        Some(unit) => *parse_unit(&unit.text)
            .map_err(|error| diagnostic(format!("unknown unit `{}`: {error}", unit.text)))?
            .dimension(),
        None => Dimension::dimensionless(),
    };
    let form = match field_form(ty) {
        Ok(form) => form,
        Err(FieldFormError::Contradiction { type_form, .. }) => type_form,
        Err(FieldFormError::Unknown { name, marker }) => {
            return Err(diagnostic(format!(
                "cannot determine the topological form of field type `{name}` (marker {marker:?})"
            )));
        }
    };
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
        BinOp::Mod => "%",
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
    use physis_syntax::Span;
    use physis_syntax::ast::{BinOp, Expr, ExprKind, TypeRef};
    use physis_syntax::{ast::Dimension, parse};

    fn scope() -> Scope {
        let items = parse("field T : Scalar<K> @Cell over Tank = 293.15<K>").unwrap();
        Scope::from_items(&items)
    }

    fn expr(kind: ExprKind) -> Expr {
        Expr::new(kind, Span::new(0, 0))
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
        let call = expr(ExprKind::Call {
            callee: Box::new(expr(ExprKind::Ident("mystery".to_string()))),
            args: vec![],
        });
        let error = scope().translate(&call).expect_err("unknown function");
        assert!(error.message.contains("mystery"));
    }

    #[test]
    fn comparisons_are_not_terms() {
        let comparison = expr(ExprKind::Binary {
            op: BinOp::Lt,
            lhs: Box::new(expr(ExprKind::Ident("T".to_string()))),
            rhs: Box::new(expr(ExprKind::Number("1".to_string()))),
        });
        let error = scope().translate(&comparison).expect_err("comparison");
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
        let quantity = expr(ExprKind::Quantity {
            value: Box::new(expr(ExprKind::Ident("T".to_string()))),
            unit: Dimension::new("K"),
        });
        assert!(scope().translate(&quantity).is_err());
    }
}
