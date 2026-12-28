//! Expand lexical bindings before identifying differential operators. Pointwise
//! fragments then lower to scalar expressions over field slots and SI values.

use crate::{Error, Scalar};
use physis_core::parse_unit;
use physis_syntax::{
    Span,
    ast::{Argument, BinOp, Expr, ExprKind as E, Field, Frame, Function, Item, Law, Stmt, UnaryOp},
};

pub(crate) struct Context<'a> {
    items: &'a [Item],
    dim: usize,
    fields: &'a [String],
    law: Option<&'a Law>,
}

/// Arguments are expressions in the caller's environment. Anything free in a
/// function body refers to the module, never to the caller's local bindings.
enum Scope<'a> {
    Module,
    Law(&'a Law),
    Call {
        function: &'a Function,
        args: &'a [Argument],
        caller: &'a Scope<'a>,
    },
}

// Cap both a cycle/long chain and the total work of a branching expansion.
// The checker also diagnoses ordinary recursion, but the compiler can be
// passed a hand-constructed AST.
const MAX_DEPTH: usize = 64;
const MAX_NODES: usize = 4096;

struct Expansion<'a, 'src> {
    context: &'a Context<'src>,
    remaining: usize,
    inline_vectors: bool,
}

impl<'a> Context<'a> {
    pub(crate) fn new(
        items: &'a [Item],
        dim: usize,
        fields: &'a [String],
        law: Option<&'a Law>,
    ) -> Self {
        Self {
            items,
            dim,
            fields,
            law,
        }
    }

    /// Keep vector field names intact while matching fluxes and derivatives.
    pub(crate) fn expand(&self, expr: &Expr) -> Result<Expr, Error> {
        self.expand_with(expr, false)
    }

    fn expand_with(&self, expr: &Expr, inline_vectors: bool) -> Result<Expr, Error> {
        let scope = self.law.map_or(Scope::Module, Scope::Law);
        Expansion {
            context: self,
            remaining: MAX_NODES,
            inline_vectors,
        }
        .node(expr, &scope, 0)
    }

    pub(crate) fn initial(&self, field: &Field) -> Result<Scalar, Error> {
        let init = initializer(field)?;
        let mut expr = self.expand_with(init, true)?;
        inherit_unit(&mut expr, init, field);
        self.pointwise(&expr)?.scalar(expr.span)?.fold(expr.span)
    }

    pub(crate) fn initial_vector(&self, field: &Field) -> Result<Vec<Scalar>, Error> {
        let init = initializer(field)?;
        let mut expanded = self.expand_with(init, true)?;
        inherit_vector_units(&mut expanded, init, field);
        let Value::Vector(values) = self.pointwise(&expanded)? else {
            return Err(Error::new(init.span, "expected a vector initial value"));
        };
        values.into_iter().map(|v| v.fold(init.span)).collect()
    }

    /// Project vector balances at compile time so that all component fields
    /// read the same stage state and use the existing scalar kernels.
    pub(crate) fn component(&self, expr: &Expr, axis: Option<usize>) -> Result<Scalar, Error> {
        match axis {
            Some(i) => Ok(self.vector(expr)?[i].clone()),
            None => self.scalar(expr),
        }
    }

    pub(crate) fn width(&self, expr: &Expr) -> Result<usize, Error> {
        Ok(match self.pointwise(&self.expand_with(expr, true)?)? {
            Value::Scalar(_) => 1,
            Value::Vector(v) => v.len(),
        })
    }

    pub(crate) fn scalar(&self, expr: &Expr) -> Result<Scalar, Error> {
        let expr = self.expand_with(expr, true)?;
        self.pointwise(&expr)?.scalar(expr.span)?.fold(expr.span)
    }

    pub(crate) fn vector(&self, expr: &Expr) -> Result<[Scalar; 3], Error> {
        let expr = self.expand_with(expr, true)?;
        let Value::Vector(v) = self.pointwise(&expr)? else {
            return Err(Error::new(expr.span, "expected a vector expression"));
        };
        let mut components = [Scalar::Const(0.), Scalar::Const(0.), Scalar::Const(0.)];
        for (target, value) in components.iter_mut().zip(v) {
            *target = value.fold(expr.span)?;
        }
        Ok(components)
    }

    fn pointwise(&self, expr: &Expr) -> Result<Value, Error> {
        Lower {
            dim: self.dim,
            fields: self.fields,
            remaining: MAX_NODES,
        }
        .value(expr)
    }
}

fn initializer(field: &Field) -> Result<&Expr, Error> {
    field.init.as_ref().ok_or_else(|| {
        Error::new(
            field.span,
            format!("field `{}` needs an explicit initial value", field.name),
        )
    })
}

/// Only a bare (possibly signed) numeric literal inherits the field's unit.
/// An expression that happened to fold to a number retains its own units.
fn inherit_unit(expanded: &mut Expr, original: &Expr, field: &Field) {
    let mut value = original;
    while let E::Unary {
        op: UnaryOp::Pos | UnaryOp::Neg,
        expr,
    } = &value.kind
    {
        value = expr;
    }
    if matches!(value.kind, E::Number(_))
        && let Some(unit) = &field.ty.unit
    {
        expanded.kind = E::Quantity {
            value: Box::new(expanded.clone()),
            unit: unit.clone(),
        };
    }
}

fn inherit_vector_units(expanded: &mut Expr, init: &Expr, field: &Field) {
    if let (E::Tuple(values), E::Tuple(originals)) = (&mut expanded.kind, &init.kind) {
        for (value, original) in values.iter_mut().zip(originals) {
            inherit_unit(value, original, field);
        }
    }
}

impl Expansion<'_, '_> {
    fn node(&mut self, expr: &Expr, scope: &Scope<'_>, depth: usize) -> Result<Expr, Error> {
        if depth >= MAX_DEPTH || self.remaining == 0 {
            return Err(Error::new(
                expr.span,
                "expression expansion exceeded its limit; check for recursive bindings",
            ));
        }
        self.remaining -= 1;
        let next = depth + 1;
        let mut child = |e: &Expr| self.node(e, scope, next).map(Box::new);
        let kind = match &expr.kind {
            E::Ident(name) => return self.ident(expr, name, scope, next),
            E::Number(_) | E::GradOp => return Ok(expr.clone()),
            E::Tuple(items) => E::Tuple(
                items
                    .iter()
                    .map(|e| self.node(e, scope, next))
                    .collect::<Result<_, _>>()?,
            ),
            E::Quantity { value, unit } => E::Quantity {
                value: child(value)?,
                unit: unit.clone(),
            },
            E::Unary { op, expr } => E::Unary {
                op: *op,
                expr: child(expr)?,
            },
            E::Binary { op, lhs, rhs } => E::Binary {
                op: *op,
                lhs: child(lhs)?,
                rhs: child(rhs)?,
            },
            E::Index { base, index } => E::Index {
                base: child(base)?,
                index: child(index)?,
            },
            E::Partial { var, expr } => E::Partial {
                var: var.clone(),
                expr: child(expr)?,
            },
            E::MaterialDerivative(value) => E::MaterialDerivative(child(value)?),
            E::Grad(value) => E::Grad(child(value)?),
            E::Divergence(value) => E::Divergence(child(value)?),
            E::Abs(value) => E::Abs(child(value)?),
            E::FrameConversion {
                target: Frame::Eulerian,
                expr,
            } => return self.node(expr, scope, next),
            E::Member { base, name } => return self.member(base, name, scope, next, expr.span),
            E::Call { callee, args } => {
                let E::Ident(name) = &callee.kind else {
                    return Err(Error::new(
                        callee.span,
                        "only named functions are supported",
                    ));
                };
                if args.iter().any(|a| matches!(a, Argument::Named { .. })) {
                    return Err(Error::new(
                        expr.span,
                        "only positional function arguments are supported",
                    ));
                }
                if !matches!(name.as_str(), "abs" | "sqrt")
                    && let Some(function) = self.context.items.iter().find_map(|item| match item {
                        Item::Function(f) if f.name == *name => Some(f),
                        _ => None,
                    })
                {
                    if function.params.len() != args.len() {
                        return Err(Error::new(
                            expr.span,
                            format!("`{name}` expects {} arguments", function.params.len()),
                        ));
                    }
                    let call = Scope::Call {
                        function,
                        args,
                        caller: scope,
                    };
                    return self.node(&function.body, &call, next);
                }
                let mut values = Vec::new();
                for arg in args {
                    if let Argument::Positional(e) = arg {
                        values.push(Argument::Positional(self.node(e, scope, next)?));
                    }
                }
                E::Call {
                    callee: callee.clone(),
                    args: values,
                }
            }
            _ => {
                return Err(Error::new(
                    expr.span,
                    "unsupported expression in an evolution law",
                ));
            }
        };
        Ok(Expr::new(kind, expr.span))
    }

    fn ident(
        &mut self,
        expr: &Expr,
        name: &str,
        scope: &Scope<'_>,
        next: usize,
    ) -> Result<Expr, Error> {
        match scope {
            Scope::Law(law) => {
                for stmt in &law.body {
                    if let Stmt::Let {
                        name: local, value, ..
                    } = stmt
                        && name == local
                    {
                        return self.node(value, scope, next);
                    }
                }
            }
            Scope::Call {
                function,
                args,
                caller,
            } => {
                for (param, arg) in function.params.iter().zip(*args) {
                    if param.name == name
                        && let Argument::Positional(e) = arg
                    {
                        return self.node(e, caller, next);
                    }
                }
            }
            Scope::Module => {}
        }
        if self.inline_vectors
            && let Some(field) = self.context.items.iter().find_map(|item| match item {
                Item::Field(f) if f.name == name && f.ty.name == "Vector" => Some(f),
                _ => None,
            })
        {
            // A vector with an evolution law is stored componentwise. Only
            // prescribed velocities should re-evaluate their initializer.
            let component = |i| format!("{name}[{i}]");
            if self.context.fields.contains(&component(0)) {
                let slots = (0..self.context.dim)
                    .map(|i| Expr::new(E::Ident(component(i)), expr.span))
                    .collect();
                return Ok(Expr::new(E::Tuple(slots), expr.span));
            }
            let init = initializer(field)?;
            let mut expanded = self.node(init, &Scope::Module, next)?;
            inherit_vector_units(&mut expanded, init, field);
            return Ok(expanded);
        }
        Ok(expr.clone())
    }

    fn member(
        &mut self,
        base: &Expr,
        key: &str,
        scope: &Scope<'_>,
        next: usize,
        span: Span,
    ) -> Result<Expr, Error> {
        let (owner, phase) = match &base.kind {
            E::Member { base, name } => (&**base, Some(name)),
            _ => (base, None),
        };
        let E::Ident(name) = &owner.kind else {
            return Err(Error::new(span, "expected a material or phase property"));
        };
        let owner = match scope {
            Scope::Law(law) => law
                .params
                .iter()
                .find(|p| p.name == *name)
                .map_or(name, |p| &p.ty.name),
            _ => name,
        };
        let material = self
            .context
            .items
            .iter()
            .find_map(|item| match item {
                Item::Material(m) if m.name == *owner => Some(m),
                _ => None,
            })
            .ok_or_else(|| Error::new(span, format!("unknown material `{owner}`")))?;
        let (entries, rules) = if let Some(phase) = phase {
            let phase = material
                .phases
                .iter()
                .find(|p| p.name == *phase)
                .ok_or_else(|| Error::new(span, format!("unknown phase `{owner}.{phase}`")))?;
            (&phase.entries, &phase.constitutive)
        } else {
            (&material.entries, &material.constitutive)
        };
        if rules.iter().any(|rule| rule.target == key) {
            return Err(Error::new(
                span,
                format!(
                    "constitutive property `{key}` is unsupported; express its dependence directly in the law"
                ),
            ));
        }
        let mut matching = entries.iter().filter(|entry| entry.name == key);
        let binding = matching
            .next()
            .ok_or_else(|| Error::new(span, format!("unknown material property `{key}`")))?;
        if matching.next().is_some() {
            return Err(Error::new(
                span,
                format!("duplicate material property `{key}`"),
            ));
        }
        self.node(&binding.value, &Scope::Module, next)
    }
}

enum Value {
    Scalar(Scalar),
    Vector(Vec<Scalar>),
}

impl Value {
    fn scalar(self, span: Span) -> Result<Scalar, Error> {
        match self {
            Self::Scalar(value) => Ok(value),
            Self::Vector(_) => Err(Error::new(
                span,
                "expected a scalar expression, found a vector",
            )),
        }
    }

    fn map(self, op: impl Fn(Scalar) -> Scalar) -> Self {
        match self {
            Self::Scalar(value) => Self::Scalar(op(value)),
            Self::Vector(values) => Self::Vector(values.into_iter().map(op).collect()),
        }
    }

    fn magnitude(self) -> Self {
        Self::Scalar(match self {
            Self::Scalar(v) => Scalar::Abs(Box::new(v)),
            Self::Vector(v) => {
                let norm = v
                    .into_iter()
                    .map(|x| Scalar::Pow(Box::new(x), 2))
                    .fold(Scalar::Const(0.), |acc, x| {
                        Scalar::Add(Box::new(acc), Box::new(x))
                    });
                Scalar::Sqrt(Box::new(norm))
            }
        })
    }
}

struct Lower<'a> {
    fields: &'a [String],
    dim: usize,
    remaining: usize,
}

impl Lower<'_> {
    fn charge(&mut self, cost: usize, span: Span) -> Result<(), Error> {
        self.remaining = self
            .remaining
            .checked_sub(cost)
            .ok_or_else(|| Error::new(span, "pointwise expression is too large"))?;
        Ok(())
    }

    fn value(&mut self, expr: &Expr) -> Result<Value, Error> {
        let span = expr.span;
        self.charge(1, span)?;
        match &expr.kind {
            E::Ident(name) if name == "x" => {
                Ok(Value::Vector((0..self.dim).map(Scalar::Coord).collect()))
            }
            E::Ident(name) if name == "t" => Ok(Value::Scalar(Scalar::Time)),
            E::Ident(name) => self
                .fields
                .iter()
                .position(|field| field == name)
                .map(|index| Value::Scalar(Scalar::Field(index)))
                .ok_or_else(|| Error::new(span, format!("unknown scalar field `{name}`"))),
            E::Number(number) => {
                let n = number
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| Error::new(span, "expected a finite number"))?;
                Ok(Value::Scalar(Scalar::Const(n)))
            }
            E::Quantity { value, unit } => {
                let unit = parse_unit(&unit.text)
                    .map_err(|err| Error::new(span, format!("invalid quantity unit: {err}")))?;
                let scale = unit.scale();
                Ok(self
                    .value(value)?
                    .map(|v| Scalar::Mul(Box::new(v), Box::new(Scalar::Const(scale)))))
            }
            E::Tuple(items) => {
                if items.len() != self.dim {
                    return Err(Error::new(
                        span,
                        format!(
                            "expected {} vector components, found {}",
                            self.dim,
                            items.len()
                        ),
                    ));
                }
                Ok(Value::Vector(
                    items
                        .iter()
                        .map(|e| self.value(e)?.scalar(e.span))
                        .collect::<Result<_, _>>()?,
                ))
            }
            E::Index { base, index } => {
                let Value::Vector(mut vector) = self.value(base)? else {
                    return Err(Error::new(base.span, "indexing requires a vector"));
                };
                let i = self
                    .value(index)?
                    .scalar(index.span)?
                    .constant(index.span)?;
                if i.fract() != 0. || !(0.0..vector.len() as f64).contains(&i) {
                    return Err(Error::new(
                        index.span,
                        format!("component {i} out of bounds for a {}D vector", self.dim),
                    ));
                }
                Ok(Value::Scalar(vector.swap_remove(i as usize)))
            }
            E::Unary {
                op: UnaryOp::Pos,
                expr,
            } => self.value(expr),
            E::Unary {
                op: UnaryOp::Neg,
                expr,
            } => Ok(self.value(expr)?.map(|v| Scalar::Neg(Box::new(v)))),
            E::Abs(value) => Ok(self.value(value)?.magnitude()),
            E::Binary { op, lhs, rhs } => self.binary(*op, lhs, rhs, span),
            E::Call { callee, args } => self.call(callee, args, span),
            _ => Err(Error::new(
                span,
                "expected a pointwise scalar or vector expression",
            )),
        }
    }

    fn binary(&mut self, op: BinOp, lhs: &Expr, rhs: &Expr, span: Span) -> Result<Value, Error> {
        use Value::{Scalar as S, Vector as V};
        let before = self.remaining;
        let a = self.value(lhs)?;
        let middle = self.remaining;
        let b = self.value(rhs)?;
        // Scalar broadcasting duplicates a subtree. Charge these copies before
        // allocating them, including when the scalar itself contains dot products.
        let copies = self.dim - 1;
        match (op, a, b) {
            (BinOp::Add | BinOp::Sub, a, b) => {
                let pair = |x, y| {
                    if op == BinOp::Add {
                        Scalar::Add(Box::new(x), Box::new(y))
                    } else {
                        Scalar::Sub(Box::new(x), Box::new(y))
                    }
                };
                match (a, b) {
                    (S(x), S(y)) => Ok(S(pair(x, y))),
                    (V(x), V(y)) => Ok(V(x.into_iter().zip(y).map(|(x, y)| pair(x, y)).collect())),
                    _ => Err(Error::new(
                        span,
                        "cannot add or subtract a scalar and a vector",
                    )),
                }
            }
            (BinOp::Mul, S(x), S(y)) => Ok(S(Scalar::Mul(Box::new(x), Box::new(y)))),
            (BinOp::Div, S(x), S(y)) => Ok(S(Scalar::Div(Box::new(x), Box::new(y)))),
            (BinOp::Mul, S(x), y @ V(_)) => {
                self.charge(copies * (before - middle), span)?;
                Ok(y.map(|v| Scalar::Mul(Box::new(x.clone()), Box::new(v))))
            }
            (BinOp::Mul | BinOp::Div, x @ V(_), S(y)) => {
                self.charge(copies * (middle - self.remaining), span)?;
                Ok(x.map(|v| {
                    if op == BinOp::Mul {
                        Scalar::Mul(Box::new(v), Box::new(y.clone()))
                    } else {
                        Scalar::Div(Box::new(v), Box::new(y.clone()))
                    }
                }))
            }
            (BinOp::Dot, V(x), V(y)) => Ok(S(x
                .into_iter()
                .zip(y)
                .map(|(x, y)| Scalar::Mul(Box::new(x), Box::new(y)))
                .fold(Scalar::Const(0.), |acc, p| {
                    Scalar::Add(Box::new(acc), Box::new(p))
                }))),
            (BinOp::Cross, V(x), V(y)) if self.dim == 3 => {
                // Each input occurs in two distinct output components.
                self.charge(before - self.remaining, span)?;
                let product = |j: usize, k: usize| {
                    Scalar::Mul(Box::new(x[j].clone()), Box::new(y[k].clone()))
                };
                Ok(V((0..3)
                    .map(|i| {
                        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                        Scalar::Sub(Box::new(product(j, k)), Box::new(product(k, j)))
                    })
                    .collect()))
            }
            (BinOp::Pow, S(x), S(y)) => {
                let power = y.constant(rhs.span)?;
                if power == 0.5 {
                    Ok(S(Scalar::Sqrt(Box::new(x))))
                } else if power.fract() == 0.
                    && power > f64::from(i32::MIN)
                    && power <= f64::from(i32::MAX)
                {
                    Ok(S(Scalar::Pow(Box::new(x), power as i32)))
                } else {
                    Err(Error::new(
                        rhs.span,
                        "only integer powers and square roots are supported",
                    ))
                }
            }
            (BinOp::Mod, S(x), S(y)) => Ok(S(Scalar::Const(
                x.constant(lhs.span)? % y.constant(rhs.span)?,
            ))),
            _ => Err(Error::new(
                span,
                format!("unsupported pointwise operands for `{op:?}`"),
            )),
        }
    }

    fn call(&mut self, callee: &Expr, args: &[Argument], span: Span) -> Result<Value, Error> {
        let E::Ident(name) = &callee.kind else {
            return Err(Error::new(
                callee.span,
                "only named functions are supported",
            ));
        };
        let arg = |a: &Argument| match a {
            Argument::Positional(value) => self.value(value),
            _ => Err(Error::new(span, "expected positional arguments")),
        };
        let mut values = args.iter().map(arg);
        let x = values.next().ok_or_else(|| {
            Error::new(span, format!("`{name}` requires at least one argument"))
        })??;
        if matches!(name.as_str(), "min" | "max") {
            let op = if name == "min" {
                Scalar::Min
            } else {
                Scalar::Max
            };
            let mut terms = vec![x.scalar(span)?];
            for next in values {
                terms.push(next?.scalar(span)?);
            }
            // Balanced reduction keeps evaluation depth logarithmic in arity.
            while terms.len() > 1 {
                let mut iter = terms.into_iter();
                terms = Vec::new();
                while let Some(left) = iter.next() {
                    terms.push(match iter.next() {
                        Some(right) => op(Box::new(left), Box::new(right)),
                        None => left,
                    });
                }
            }
            return Ok(Value::Scalar(terms.remove(0)));
        }
        if args.len() != 1 {
            return Err(Error::new(span, format!("`{name}` requires one argument")));
        }
        if name == "abs" {
            return Ok(x.magnitude());
        }
        let arg = Box::new(x.scalar(span)?);
        Ok(Value::Scalar(match name.as_str() {
            "sin" => Scalar::Sin(arg),
            "cos" => Scalar::Cos(arg),
            "exp" => Scalar::Exp(arg),
            "log" | "ln" => Scalar::Ln(arg),
            "sqrt" => Scalar::Sqrt(arg),
            _ => {
                return Err(Error::new(
                    callee.span,
                    format!("unsupported pointwise function `{name}`"),
                ));
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physis_syntax::parse;

    fn expression(source: &str) -> Expr {
        let Item::Function(f) = parse(&format!("function wrapper() = {source}"))
            .expect("valid expression")
            .pop()
            .unwrap()
        else {
            panic!("expected function")
        };
        f.body
    }

    #[test]
    fn scalar_constants_are_evaluated_in_si() {
        let ctx = Context::new(&[], 2, &[], None);
        for (input, expected) in [
            ("2<km> - 40<cm>", 1999.6),
            ("10<ms> / 1<s>", 0.01),
            ("max(1, min(4, 6), 2, 0, 3)", 4.),
            ("sin(0) + cos(0) + log(exp(3))", 4.),
            ("2^3 + 9^(1/2) - sqrt(16)", 7.),
            ("abs(-3) + |-1|", 4.),
            ("dot((2, -1), (3, 2))", 4.),
            ("|(3,4)<cm/s>|", 0.05),
        ] {
            let actual = ctx.scalar(&expression(input)).unwrap();
            let Scalar::Const(value) = actual else {
                panic!("unfolded {actual:?}")
            };
            assert!((value - expected).abs() < 1e-12, "{input} = {value}");
        }
    }

    #[test]
    fn prescribed_velocity_and_indexing_use_si_and_the_active_dimension() {
        let items = parse(
            "field v : Vector<cm/s> @Edge over Box = (-2, 5)
            field w : Vector<m/s> @Edge over Box = (x[1] / 1<s>, t * 1<m/s²>)",
        )
        .unwrap();
        let ctx = Context::new(&items, 2, &[], None);
        assert_eq!(
            ctx.vector(&expression("2 * v")).unwrap(),
            [Scalar::Const(-0.04), Scalar::Const(0.1), Scalar::Const(0.)]
        );
        assert_eq!(
            ctx.scalar(&expression("v[1]")).unwrap(),
            Scalar::Const(0.05)
        );
        let [vx, vy, vz] = ctx.vector(&expression("w")).unwrap();
        assert_eq!(
            vx,
            Scalar::Div(Box::new(Scalar::Coord(1)), Box::new(Scalar::Const(1.)))
        );
        assert_eq!(
            vy,
            Scalar::Mul(Box::new(Scalar::Time), Box::new(Scalar::Const(1.)))
        );
        assert_eq!(vz, Scalar::Const(0.));
        let ctx3 = Context::new(&items, 3, &[], None);
        assert_eq!(ctx3.scalar(&expression("x[2]")).unwrap(), Scalar::Coord(2));
        assert!(
            ctx3.vector(&expression("v"))
                .unwrap_err()
                .message
                .contains("3 vector")
        );
        for source in ["x[2]", "v[-1]", "x[0.5]"] {
            let expr = expression(source);
            let E::Index { index, .. } = &expr.kind else {
                panic!("expected component")
            };
            let err = ctx.scalar(&expr).unwrap_err();
            assert_eq!(err.span, index.span);
            assert!(err.message.contains("out of bounds"));
        }
    }

    #[test]
    fn direct_field_literals_take_the_declared_unit_once() {
        let items = parse(
            "field s : Scalar<cm> @Cell over Box = -25
            field u : Scalar<cm> @Cell over Box = 250<mm>",
        )
        .unwrap();
        let ctx = Context::new(&items, 2, &[], None);
        for (item, expected) in items.iter().zip([-0.25, 0.25]) {
            let Item::Field(field) = item else {
                panic!("expected field")
            };
            assert_eq!(ctx.initial(field).unwrap(), Scalar::Const(expected));
        }
    }

    #[test]
    fn lowering_inlines_material_aliases_function_arguments_and_flux_lets() {
        let items = parse(
            "material M { phase P { alpha: 2<cm²/s> } }
            function flux(u, k) = k * grad(u)
            law Transport(m: M) over Box {
                let j = flux(concentration, m.P.alpha)
                ∂concentration/∂t == div(j)
            }",
        )
        .unwrap();
        let Item::Law(law) = &items[2] else {
            panic!("expected law")
        };
        let names = ["concentration".to_owned()];
        let ctx = Context::new(&items, 2, &names, Some(law));
        let Stmt::Equation { rhs, .. } = &law.body[1] else {
            panic!("expected evolution")
        };
        assert_eq!(
            ctx.expand(rhs).unwrap(),
            expression("div(2<cm²/s> * grad(concentration))")
        );
        assert_eq!(
            ctx.scalar(&expression("m.P.alpha")).unwrap(),
            Scalar::Const(0.0002)
        );
    }

    #[test]
    fn arguments_use_caller_bindings_and_functions_keep_global_symbols() {
        let items = parse(
            "function total(n) = u + n
            function relay(u) = total(u)
            law Flow() over Box {
                let twice = 4
                ∂u/∂t == relay(twice)
            }",
        )
        .unwrap();
        let Item::Law(law) = &items[2] else {
            panic!("expected law")
        };
        let names = ["u".to_owned()];
        let ctx = Context::new(&items, 2, &names, Some(law));
        let Stmt::Equation { rhs, .. } = &law.body[1] else {
            panic!("expected equation")
        };
        assert_eq!(
            ctx.scalar(rhs).unwrap(),
            Scalar::Add(Box::new(Scalar::Field(0)), Box::new(Scalar::Const(4.)))
        );
    }

    #[test]
    fn expansion_has_a_depth_and_a_size_bound() {
        let items = parse(
            "function recurse(u) = recurse(u)
            function duplicate(u) = u + u",
        )
        .unwrap();
        let ctx = Context::new(&items, 2, &[], None);
        let mut duplicated = "1".to_owned();
        for _ in 0..14 {
            duplicated = format!("duplicate({duplicated})");
        }
        for input in ["recurse(1)", duplicated.as_str()] {
            let error = ctx.expand(&expression(input)).unwrap_err();
            assert!(error.message.contains("expansion exceeded"));
        }
    }

    #[test]
    fn invalid_or_unsupported_operands_never_become_numbers() {
        let ctx = Context::new(&[], 2, &[], None);
        for input in [
            "1 / 0",
            "sqrt(-1)",
            "ln(0)",
            "1e308<km>",
            "x",
            "grad(1)",
            "1^(1/3)",
        ] {
            let e = expression(input);
            let error = ctx.scalar(&e).unwrap_err();
            assert!(error.span.start >= e.span.start && error.span.end <= e.span.end);
        }
    }
}
