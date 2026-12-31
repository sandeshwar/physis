//! Evaluates the local checks of an energy law.
//!
//! A thermal law may state facts about its own coefficients next to the energy
//! balance, as in `alpha == 1.437e-7<m²/s>` for a `let alpha = …`. The solver
//! does not integrate such an equation, so it is checked once, before the run,
//! against the declared material constants and the uniform initial fields. A
//! check that is false or cannot be evaluated stops the run.

use std::collections::BTreeMap;

use physis_core::parse_unit;
use physis_syntax::ast::{
    Argument, BinOp, Expr, ExprKind, Item, Law, Material, Member, Stmt, UnaryOp,
};

/// Relative tolerance of a check: the literal is usually a rounded value.
const TOLERANCE: f64 = 1e-3;

/// Nested calls and references an expression may go through.
const MAX_DEPTH: usize = 64;

/// A value in SI units, with one entry per vector component.
type Value = Vec<f64>;

struct Scope<'a> {
    items: &'a [Item],
    law: &'a Law,
    /// Values of `let` bindings or function parameters.
    names: BTreeMap<&'a str, Value>,
    /// A function body sees its parameters and nothing else.
    inside_function: bool,
}

/// Checks that `name == value` holds, where `name` is a `let` of the law.
pub(crate) fn check_local(
    law: &Law,
    name: &Expr,
    value: &Expr,
    items: &[Item],
) -> Result<(), String> {
    let mut scope = Scope {
        items,
        law,
        names: BTreeMap::new(),
        inside_function: false,
    };
    for stmt in &law.body {
        if let Stmt::Let { name, value, .. } = stmt
            && let Some(found) = scope.value(value, 0)
        {
            scope.names.insert(name, found);
        }
    }
    let label = match &name.kind {
        ExprKind::Ident(name) => name.as_str(),
        _ => "the left side",
    };
    let scalar = |expr| match scope.value(expr, 0)?[..] {
        [value] => Some(value),
        _ => None,
    };
    let (Some(left), Some(right)) = (scalar(name), scalar(value)) else {
        return Err(format!(
            "cannot evaluate the check on `{label}`: the solver does not integrate it, and it is \
             not a scalar made of declared constants and uniform initial fields"
        ));
    };
    if (left - right).abs() <= TOLERANCE * right.abs() {
        return Ok(());
    }
    Err(format!(
        "the check on `{label}` does not hold: it is {left:e} from the declared constants and \
         initial fields, but the law states {right:e} (SI units)"
    ))
}

impl<'a> Scope<'a> {
    fn value(&self, expr: &'a Expr, depth: usize) -> Option<Value> {
        if depth > MAX_DEPTH {
            return None;
        }
        let eval = |expr: &'a Expr| self.value(expr, depth + 1);
        let found = match &expr.kind {
            ExprKind::Number(text) => vec![text.parse().ok()?],
            ExprKind::Tuple(parts) => parts
                .iter()
                .map(|part| match eval(part)?.as_slice() {
                    [component] => Some(*component),
                    _ => None,
                })
                .collect::<Option<_>>()?,
            ExprKind::Quantity { value, unit } => {
                let scale = parse_unit(&unit.text).ok()?.scale();
                eval(value)?.into_iter().map(|v| v * scale).collect()
            }
            ExprKind::Unary { op, expr } => match op {
                UnaryOp::Neg => eval(expr)?.into_iter().map(|v| -v).collect(),
                UnaryOp::Pos => eval(expr)?,
                UnaryOp::Not => return None,
            },
            ExprKind::Binary { op, lhs, rhs } => binary(*op, &eval(lhs)?, &eval(rhs)?)?,
            ExprKind::Abs(inner) => match eval(inner)?.as_slice() {
                [value] => vec![value.abs()],
                _ => return None,
            },
            ExprKind::Index { base, index } => {
                let ExprKind::Number(index) = &index.kind else {
                    return None;
                };
                vec![*eval(base)?.get(index.parse::<usize>().ok()?)?]
            }
            ExprKind::FrameConversion { expr, .. } => eval(expr)?,
            ExprKind::Ident(name) => match self.names.get(name.as_str()) {
                Some(value) => value.clone(),
                None if self.inside_function => return None,
                None => eval(self.initial_field(name)?)?,
            },
            ExprKind::Member { base, name } => {
                if self.inside_function {
                    return None;
                }
                eval(self.material_property(base, name)?)?
            }
            ExprKind::Call { callee, args } => self.call(callee, args, depth)?,
            _ => return None,
        };
        found.iter().all(|v| v.is_finite()).then_some(found)
    }

    /// The initial value of a field of the module or of one of its bodies.
    fn initial_field(&self, name: &str) -> Option<&'a Expr> {
        self.items
            .iter()
            .flat_map(|item| match item {
                Item::Field(field) => vec![field],
                Item::Body(body) => body
                    .entries
                    .iter()
                    .filter_map(|entry| match entry {
                        Member::Field(field) => Some(field),
                        Member::Property(_) => None,
                    })
                    .collect(),
                _ => Vec::new(),
            })
            .find(|field| field.name == name)?
            .init
            .as_ref()
    }

    fn material(&self, name: &str) -> Option<&'a Material> {
        // `m` in `law L(m: Water)` stands for the material `Water`.
        let name = self
            .law
            .params
            .iter()
            .find(|param| param.name == name)
            .map_or(name, |param| param.ty.name.as_str());
        self.items.iter().find_map(|item| match item {
            Item::Material(material) if material.name == name => Some(material),
            _ => None,
        })
    }

    /// `m.rho` or `m.Liquid.rho`. A property with a constitutive law has no
    /// single value.
    fn material_property(&self, base: &Expr, name: &str) -> Option<&'a Expr> {
        let (entries, constitutive) = match &base.kind {
            ExprKind::Ident(owner) => {
                let material = self.material(owner)?;
                (&material.entries, &material.constitutive)
            }
            ExprKind::Member { base, name: phase } => {
                let ExprKind::Ident(owner) = &base.kind else {
                    return None;
                };
                let material = self.material(owner)?;
                let phase = material.phases.iter().find(|p| p.name == *phase)?;
                (&phase.entries, &phase.constitutive)
            }
            _ => return None,
        };
        if constitutive.iter().any(|law| law.target == name) {
            return None;
        }
        entries
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| &entry.value)
    }

    fn call(&self, callee: &Expr, args: &'a [Argument], depth: usize) -> Option<Value> {
        let ExprKind::Ident(name) = &callee.kind else {
            return None;
        };
        let function = self.items.iter().find_map(|item| match item {
            Item::Function(function) if function.name == *name => Some(function),
            _ => None,
        });
        let Some(function) = function else {
            let [Argument::Positional(arg)] = args else {
                return None;
            };
            let [arg] = self.value(arg, depth + 1)?[..] else {
                return None;
            };
            return Some(vec![match name.as_str() {
                "abs" => arg.abs(),
                "sqrt" => arg.sqrt(),
                "exp" => arg.exp(),
                "ln" => arg.ln(),
                "sin" => arg.sin(),
                "cos" => arg.cos(),
                "tanh" => arg.tanh(),
                "atan" => arg.atan(),
                _ => return None,
            }]);
        };
        if args.len() != function.params.len() {
            return None;
        }
        let mut names = BTreeMap::new();
        for (position, arg) in args.iter().enumerate() {
            let (param, value) = match arg {
                Argument::Positional(value) => (&function.params[position], value),
                Argument::Named { name, value } => (
                    function.params.iter().find(|param| param.name == *name)?,
                    value,
                ),
            };
            let value = self.value(value, depth + 1)?;
            if names.insert(param.name.as_str(), value).is_some() {
                return None;
            }
        }
        Scope {
            items: self.items,
            law: self.law,
            names,
            inside_function: true,
        }
        .value(&function.body, depth + 1)
    }
}

fn binary(op: BinOp, lhs: &[f64], rhs: &[f64]) -> Option<Value> {
    let each = |f: fn(f64, f64) -> f64| -> Option<Value> {
        (lhs.len() == rhs.len()).then(|| lhs.iter().zip(rhs).map(|(a, b)| f(*a, *b)).collect())
    };
    match (op, lhs, rhs) {
        (BinOp::Add, ..) => each(|a, b| a + b),
        (BinOp::Sub, ..) => each(|a, b| a - b),
        (BinOp::Dot, ..) => Some(vec![each(|a, b| a * b)?.iter().sum()]),
        (BinOp::Mul, [scale], other) | (BinOp::Mul, other, [scale]) => {
            Some(other.iter().map(|v| v * scale).collect())
        }
        (BinOp::Div, _, [divisor]) => Some(lhs.iter().map(|v| v / divisor).collect()),
        (BinOp::Mod, [a], [b]) => Some(vec![a % b]),
        (BinOp::Pow, [a], [b]) => Some(vec![a.powf(*b)]),
        _ => None,
    }
}
