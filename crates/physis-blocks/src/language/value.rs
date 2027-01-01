//! Values of the expressions in a block: numbers with units, tuples and words.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use physis_core::{Dimension, Rational, parse_unit};
use physis_syntax::Span;
use physis_syntax::ast::{Argument, BinOp, Expr, ExprKind, UnaryOp};

/// Something wrong at a place in a file.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Fault {
    pub span: Span,
    pub message: String,
}

pub(super) fn fault(span: Span, message: impl Into<String>) -> Fault {
    let message = message.into();
    Fault { span, message }
}

/// A number in SI units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Number {
    pub value: f64,
    pub dimension: Dimension,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Value {
    Number(Number),
    Tuple(Vec<Value>),
    /// The id of a material.
    Word(String),
}

/// What a setting expects.
#[derive(Clone, Copy, Debug)]
pub(super) struct Kind {
    pub unit: &'static str,
    /// How to say it, with an example, or empty to name just the unit.
    pub name: &'static str,
}

impl Kind {
    fn describe(self) -> String {
        if self.name.is_empty() {
            format!("a value in {}", self.unit)
        } else {
            self.name.to_string()
        }
    }
}

pub(super) const PLAIN: Kind = Kind {
    unit: "1",
    name: "a plain number",
};
pub(super) const LENGTH: Kind = Kind {
    unit: "m",
    name: "a length such as 2<cm>",
};
pub(super) const ANGLE: Kind = Kind {
    unit: "rad",
    name: "an angle such as 45<deg>",
};
pub(super) const TIME: Kind = Kind {
    unit: "s",
    name: "a time such as 2<s>",
};
pub(super) const SPEED: Kind = Kind {
    unit: "m/s",
    name: "a speed such as 2<m/s>",
};
pub(super) const SPIN: Kind = Kind {
    unit: "rad/s",
    name: "a turning rate such as 2<rad/s>",
};
pub(super) const ACCELERATION: Kind = Kind {
    unit: "m/s^2",
    name: "an acceleration such as 9.81<m/s^2>",
};
pub(super) const TEMPERATURE: Kind = Kind {
    unit: "K",
    name: "a temperature such as 293.15<K>",
};
pub(super) const HEAT_TRANSFER: Kind = Kind {
    unit: "W/(m^2*K)",
    name: "a heat transfer such as 10<W/(m^2*K)>",
};

fn dimension_of(unit: &str) -> Dimension {
    // The units above are constants, and a test parses all of them.
    parse_unit(unit).map_or_else(|_| Dimension::dimensionless(), |unit| *unit.dimension())
}

/// The names that an expression can use.
#[derive(Clone, Debug, Default)]
pub(super) struct Names(BTreeMap<String, Value>);

impl Names {
    /// Give a value a name, which must be new.
    pub fn add(&mut self, name: &str, value: Value, span: Span) -> Result<(), Fault> {
        if self.0.contains_key(name) {
            return Err(fault(span, format!("there already is a `{name}` here")));
        }
        self.0.insert(name.to_string(), value);
        Ok(())
    }
}

impl Value {
    /// How to name it in a message.
    pub fn describe(&self) -> String {
        match self {
            Self::Number(Number { value, dimension }) if *dimension == dimension_of("1") => {
                format!("{value}")
            }
            Self::Number(Number { value, dimension }) => format!("{value} {dimension}"),
            Self::Tuple(items) => format!("a list of {}", items.len()),
            Self::Word(word) => format!("`{word}`"),
        }
    }

    /// Whether another value could stand in its place.
    pub fn is_like(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Number(a), Self::Number(b)) => a.dimension == b.dimension,
            (Self::Tuple(a), Self::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.is_like(b))
            }
            (Self::Word(_), Self::Word(_)) => true,
            _ => false,
        }
    }

    /// The number in SI units.
    pub fn number(&self, what: &str, kind: Kind, span: Span) -> Result<f64, Fault> {
        if let Self::Number(number) = self {
            let wanted = dimension_of(kind.unit);
            // An angle can also be written as a plain number.
            let plain = wanted.is_dimensionless() && !wanted.kind().is_plain();
            if number.dimension == wanted || plain && number.dimension == Dimension::dimensionless()
            {
                return Ok(number.value);
            }
        }
        Err(self.misfit(what, &kind.describe(), span))
    }

    pub fn numbers<const N: usize>(
        &self,
        what: &str,
        kind: Kind,
        span: Span,
    ) -> Result<[f64; N], Fault> {
        let expected = format!("{N} values, each {}", kind.describe());
        let Self::Tuple(items) = self else {
            return Err(self.misfit(what, &expected, span));
        };
        let numbers = (items.iter())
            .map(|item| item.number(what, kind, span))
            .collect::<Result<Vec<f64>, Fault>>()?;
        numbers
            .try_into()
            .map_err(|_| self.misfit(what, &expected, span))
    }

    pub fn word(&self, what: &str, span: Span) -> Result<&str, Fault> {
        match self {
            Self::Word(word) => Ok(word),
            _ => Err(self.misfit(what, "a material", span)),
        }
    }

    fn misfit(&self, what: &str, expected: &str, span: Span) -> Fault {
        fault(
            span,
            format!("`{what}` needs {expected}, not {}", self.describe()),
        )
    }
}

/// Values for parameters that are given by position or by name.
pub(super) fn arguments<'a>(
    of: &str,
    names: &[&str],
    args: &'a [Argument],
    span: Span,
) -> Result<Vec<Option<&'a Expr>>, Fault> {
    let mut found: Vec<Option<&Expr>> = vec![None; names.len()];
    let mut named = false;
    for (index, arg) in args.iter().enumerate() {
        let (index, value) = match arg {
            Argument::Positional(value) if named => {
                return Err(fault(value.span, "values without a name come first"));
            }
            Argument::Positional(value) => (index, value),
            Argument::Named { name, value } => {
                named = true;
                let index = names.iter().position(|known| known == name);
                let index = index.ok_or_else(|| {
                    fault(value.span, format!("{of} has no `{name}`{}", listed(names)))
                })?;
                (index, value)
            }
        };
        match found.get_mut(index) {
            None => {
                let message = format!("{of} takes {} values at most", names.len());
                return Err(fault(span, message));
            }
            Some(Some(_)) => {
                let message = format!("`{}` is given twice", names[index]);
                return Err(fault(value.span, message));
            }
            Some(slot) => *slot = Some(value),
        }
    }
    Ok(found)
}

/// The names that would have been right, for the end of a message.
pub(super) fn listed(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        _ => format!(", only {}", names.join(", ")),
    }
}

/// Work out an expression. `is_material` tells whether the library has a
/// material with this id.
pub(super) fn evaluate(
    expr: &Expr,
    names: &Names,
    is_material: &dyn Fn(&str) -> bool,
) -> Result<Value, Fault> {
    let again = |expr: &Expr| evaluate(expr, names, is_material);
    let number = |expr: &Expr| match again(expr)? {
        Value::Number(number) => Ok(number),
        other => {
            let message = format!("expected a number, not {}", other.describe());
            Err(fault(expr.span, message))
        }
    };
    let plain = |value: f64| Number {
        value,
        dimension: Dimension::dimensionless(),
    };
    let value = match &expr.kind {
        ExprKind::Number(text) => {
            let value = text.parse();
            let value = value.map_err(|_| fault(expr.span, format!("`{text}` is not a number")))?;
            Value::Number(plain(value))
        }
        ExprKind::Ident(name) => match names.0.get(name) {
            Some(value) => value.clone(),
            None if is_material(name) => Value::Word(name.clone()),
            None if name == "pi" => Value::Number(plain(PI)),
            None => {
                let message = format!(
                    "`{name}` is neither a name in this block nor a material in the library"
                );
                return Err(fault(expr.span, message));
            }
        },
        ExprKind::String(text) => Value::Word(text.clone()),
        ExprKind::Tuple(items) => Value::Tuple(items.iter().map(again).collect::<Result<_, _>>()?),
        ExprKind::Quantity { value, unit } => {
            let unit = parse_unit(&unit.text)
                .map_err(|error| fault(expr.span, format!("unit `{}`: {error}", unit.text)))?;
            let factor = Number {
                value: unit.scale(),
                dimension: *unit.dimension(),
            };
            scaled(&again(value)?, factor).ok_or_else(|| fault(expr.span, NOT_POSSIBLE))?
        }
        ExprKind::Unary { op, expr: inner } => match op {
            UnaryOp::Pos => again(inner)?,
            UnaryOp::Neg => {
                scaled(&again(inner)?, plain(-1.0)).ok_or_else(|| fault(expr.span, NOT_POSSIBLE))?
            }
            UnaryOp::Not => return Err(fault(expr.span, NOT_POSSIBLE)),
        },
        ExprKind::Binary { op, lhs, rhs } => {
            binary(*op, &again(lhs)?, &again(rhs)?).map_err(|message| fault(expr.span, message))?
        }
        ExprKind::Abs(inner) => {
            let inner = number(inner)?;
            Value::Number(Number {
                value: inner.value.abs(),
                ..inner
            })
        }
        ExprKind::Call { callee, args } => {
            let ExprKind::Ident(name) = &callee.kind else {
                return Err(fault(expr.span, NOT_POSSIBLE));
            };
            let args = args
                .iter()
                .map(|arg| match arg {
                    Argument::Positional(value) => number(value),
                    Argument::Named { value, .. } => {
                        Err(fault(value.span, format!("`{name}` takes no names")))
                    }
                })
                .collect::<Result<Vec<Number>, Fault>>()?;
            Value::Number(call(name, &args).map_err(|message| fault(expr.span, message))?)
        }
        _ => return Err(fault(expr.span, NOT_POSSIBLE)),
    };
    if let Value::Number(number) = &value
        && !number.value.is_finite()
    {
        return Err(fault(expr.span, "this has no finite value"));
    }
    Ok(value)
}

const NOT_POSSIBLE: &str = "a block cannot use this expression";

fn scaled(value: &Value, by: Number) -> Option<Value> {
    Some(match value {
        Value::Number(number) => Value::Number(Number {
            value: number.value * by.value,
            dimension: number.dimension.mul(&by.dimension)?,
        }),
        Value::Tuple(items) => Value::Tuple(
            items
                .iter()
                .map(|item| scaled(item, by))
                .collect::<Option<_>>()?,
        ),
        Value::Word(_) => return None,
    })
}

fn binary(op: BinOp, a: &Value, b: &Value) -> Result<Value, String> {
    let (Value::Number(x), Value::Number(y)) = (a, b) else {
        let product = match (op, a, b) {
            (BinOp::Mul, Value::Number(x), other) | (BinOp::Mul, other, Value::Number(x)) => {
                scaled(other, *x)
            }
            _ => None,
        };
        return product.ok_or_else(|| {
            format!(
                "cannot calculate with {} and {}",
                a.describe(),
                b.describe()
            )
        });
    };
    let same = || {
        if x.dimension == y.dimension {
            Ok(x.dimension)
        } else {
            Err(format!(
                "cannot add or subtract {} and {}",
                a.describe(),
                b.describe()
            ))
        }
    };
    let too_high = || "this unit is too complicated".to_string();
    let (value, dimension) = match op {
        BinOp::Add => (x.value + y.value, same()?),
        BinOp::Sub => (x.value - y.value, same()?),
        BinOp::Mul => (
            x.value * y.value,
            x.dimension.mul(&y.dimension).ok_or_else(too_high)?,
        ),
        BinOp::Div => (
            x.value / y.value,
            x.dimension.div(&y.dimension).ok_or_else(too_high)?,
        ),
        BinOp::Pow => {
            if y.dimension != Dimension::dimensionless() {
                return Err(format!("{} is not a plain power", b.describe()));
            }
            let dimension = if x.dimension == Dimension::dimensionless() {
                x.dimension
            } else {
                // Half powers too, as in `area^0.5`.
                let twice = 2.0 * y.value;
                let power = (twice.fract() == 0.0 && twice.abs() < 1e3)
                    .then(|| Rational::new(twice as i64, 2))
                    .flatten();
                let power = power.and_then(|power| x.dimension.pow(power));
                power.ok_or_else(too_high)?
            };
            (x.value.powf(y.value), dimension)
        }
        _ => return Err(NOT_POSSIBLE.to_string()),
    };
    Ok(Value::Number(Number { value, dimension }))
}

fn call(name: &str, args: &[Number]) -> Result<Number, String> {
    let plain = |value: f64| Number {
        value,
        dimension: Dimension::dimensionless(),
    };
    match (name, args) {
        ("sin" | "cos" | "tan", [x]) if x.dimension.is_dimensionless() => Ok(plain(match name {
            "sin" => x.value.sin(),
            "cos" => x.value.cos(),
            _ => x.value.tan(),
        })),
        ("sqrt", [x]) => {
            let half = Rational::new(1, 2).and_then(|half| x.dimension.pow(half));
            Ok(Number {
                value: x.value.sqrt(),
                dimension: half.ok_or("this unit is too complicated")?,
            })
        }
        ("min" | "max", [a, b]) if a.dimension == b.dimension => Ok(Number {
            value: if name == "min" {
                a.value.min(b.value)
            } else {
                a.value.max(b.value)
            },
            ..*a
        }),
        ("sin" | "cos" | "tan", _) => Err(format!("`{name}` takes one angle")),
        ("sqrt", _) => Err("`sqrt` takes one number".to_string()),
        ("min" | "max", _) => Err(format!("`{name}` takes two values of the same kind")),
        _ => Err(format!(
            "there is no function `{name}`, only sin, cos, tan, sqrt, min and max"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use physis_syntax::Item;
    use physis_syntax::ast::blocks::{Block, ObjectEntry};

    fn worked_out(text: &str) -> Result<Value, String> {
        let source = format!("object A {{ let x = {text} }}");
        let items = physis_syntax::parse(&source).unwrap();
        let [Item::Block(Block::Object(object))] = items.as_slice() else {
            panic!("{items:?}");
        };
        let ObjectEntry::Let(entry) = &object.entries[0] else {
            panic!("{object:?}");
        };
        let mut names = Names::default();
        let width = Value::Number(Number {
            value: 0.2,
            dimension: dimension_of("m"),
        });
        names.add("width", width, object.span).unwrap();
        let known = |name: &str| name == "oak";
        evaluate(&entry.value, &names, &known).map_err(|fault| fault.message)
    }

    #[test]
    fn numbers_carry_their_units() {
        for (text, unit, expected) in [
            ("30<cm>", "m", 0.3),
            ("0.5 * width + 1<cm>", "m", 0.11),
            ("width^2 / 4", "m^2", 0.01),
            ("sqrt(width * 5<cm>)", "m", 0.1),
            ("(width * width)^0.5", "m", 0.2),
            ("-width * cos(60<deg>)", "m", -0.1),
            ("max(width, 1<m>) - |0<m> - width|", "m", 0.8),
            ("2 * 45<deg>", "rad", PI / 2.0),
            ("sin(pi / 6)", "1", 0.5),
        ] {
            let Value::Number(number) = worked_out(text).unwrap() else {
                panic!("{text}");
            };
            assert!(
                (number.value - expected).abs() < 1e-12,
                "{text}: {number:?}"
            );
            assert_eq!(number.dimension, dimension_of(unit), "{text}");
        }
        let span = Span::new(0, 0);
        let shift = worked_out("(1, -2)<cm>").unwrap();
        assert_eq!(shift.numbers("shift", LENGTH, span), Ok([0.01, -0.02]));
        assert_eq!(worked_out("oak"), Ok(Value::Word("oak".to_string())));
    }

    #[test]
    fn mistakes_are_explained() {
        for (text, message) in [
            ("width + 2", "cannot add or subtract 0.2 m and 2"),
            ("width + 2<kg>", "cannot add or subtract 0.2 m and 2 kg"),
            ("hight", "`hight` is neither a name in this block"),
            ("2<furlong>", "unit `furlong`"),
            ("sin(width)", "`sin` takes one angle"),
            ("floor(width)", "there is no function `floor`"),
            ("1 / 0", "no finite value"),
            ("oak * 2", "cannot calculate with `oak` and 2"),
            ("1 == 2", NOT_POSSIBLE),
        ] {
            let got = worked_out(text).unwrap_err();
            assert!(got.contains(message), "{text}: {got}");
        }
        let span = Span::new(0, 0);
        let length = worked_out("width").unwrap();
        let wrong = length.number("turn", ANGLE, span).unwrap_err().message;
        assert_eq!(wrong, "`turn` needs an angle such as 45<deg>, not 0.2 m");
    }

    #[test]
    fn the_units_of_all_kinds_exist() {
        for kind in [
            PLAIN,
            LENGTH,
            ANGLE,
            TIME,
            SPEED,
            SPIN,
            ACCELERATION,
            TEMPERATURE,
            HEAT_TRANSFER,
        ] {
            assert!(parse_unit(kind.unit).is_ok(), "{kind:?}");
        }
    }
}
