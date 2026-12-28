//! Constant folding runs after SI conversion and after time-derivative isolation.
//! In particular, do not fold 0 * f to zero when f may be undefined.
use crate::{Error, Scalar};
use physis_syntax::Span;

impl Scalar {
    pub(crate) fn constant(self, span: Span) -> Result<f64, Error> {
        match self.fold(span)? {
            Self::Const(x) => Ok(x),
            _ => Err(Error::new(span, "expected a constant value")),
        }
    }

    pub(crate) fn fold(self, span: Span) -> Result<Self, Error> {
        use Scalar::*;
        let finite = |x: f64| {
            if x.is_finite() {
                Ok(Const(x))
            } else {
                Err(Error::new(span, "non-finite constant expression"))
            }
        };
        let unary = |x: Box<Scalar>, op: fn(f64) -> f64, make: fn(Box<Scalar>) -> Scalar| match x
            .fold(span)?
        {
            Const(v) => finite(op(v)),
            arg => Ok(make(Box::new(arg))),
        };
        let pair = |a: Box<Scalar>,
                    b: Box<Scalar>,
                    op: fn(f64, f64) -> f64,
                    make: fn(Box<Scalar>, Box<Scalar>) -> Scalar| {
            match (a.fold(span)?, b.fold(span)?) {
                (Const(a), Const(b)) => finite(op(a, b)),
                (a, b) => Ok(make(Box::new(a), Box::new(b))),
            }
        };
        match self {
            Field(_) | Coord(_) | Time => Ok(self),
            Const(x) => finite(x),
            Abs(x) => unary(x, f64::abs, Abs),
            Neg(x) => unary(x, |v| -v, Neg),
            Sin(x) => unary(x, f64::sin, Sin),
            Cos(x) => unary(x, f64::cos, Cos),
            Ln(x) => unary(x, f64::ln, Ln),
            Exp(x) => unary(x, f64::exp, Exp),
            Sqrt(x) => unary(x, f64::sqrt, Sqrt),
            Pow(x, n) => match x.fold(span)? {
                Const(v) => finite(v.powi(n)),
                v => Ok(Pow(Box::new(v), n)),
            },
            Min(a, b) => pair(a, b, f64::min, Min),
            Max(a, b) => pair(a, b, f64::max, Max),
            Add(a, b) => pair(a, b, |x, y| x + y, Add),
            Sub(a, b) => pair(a, b, |x, y| x - y, Sub),
            Mul(a, b) => pair(a, b, |x, y| x * y, Mul),
            Div(a, b) => {
                let denominator = b.fold(span)?;
                if denominator == Const(0.0) {
                    return Err(Error::new(span, "division by zero in equation"));
                }
                match (a.fold(span)?, denominator) {
                    (Const(x), Const(y)) => finite(x / y),
                    (x, y) => Ok(Div(Box::new(x), Box::new(y))),
                }
            }
        }
    }

    pub(crate) fn contains_field(&self) -> bool {
        use Scalar::*;
        match self {
            Field(_) => true,
            Coord(_) | Time | Const(_) => false,
            Abs(x) | Neg(x) | Sin(x) | Cos(x) | Sqrt(x) | Ln(x) | Exp(x) | Pow(x, _) => {
                x.contains_field()
            }
            Min(a, b) | Max(a, b) | Add(a, b) | Sub(a, b) | Mul(a, b) | Div(a, b) => {
                a.contains_field() || b.contains_field()
            }
        }
    }
}
