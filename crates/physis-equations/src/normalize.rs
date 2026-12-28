//! Collect and isolate first-order time derivatives. Collect signed terms on both
//! sides, keeping cell multipliers outside divergence and face coefficients
//! inside. Thus C * u_t = div(k grad u) is distinct from u_t = div(k/C grad u).
use physis_syntax::{
    Span,
    ast::{BinOp, Expr, ExprKind as E, UnaryOp},
};
use std::collections::HashSet;
mod mass;
pub(crate) use mass::isolate;

pub(crate) struct Row {
    span: Span,
    derivative: Vec<(usize, Scalar)>,
    source: Scalar,
    terms: Vec<Term>,
}

use crate::{Equation, Error, Scalar, Term, expr::Context};

impl Scalar {
    fn neg(self) -> Self {
        match self {
            Self::Const(x) => Self::Const(-x),
            Self::Neg(a) => *a,
            a => Self::Neg(Box::new(a)),
        }
    }
    fn times(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(1.), a) | (a, Self::Const(1.)) => a,
            (Self::Const(-1.), a) | (a, Self::Const(-1.)) => a.neg(),
            (a, b) => Self::Mul(Box::new(a), Box::new(b)),
        }
    }
    fn plus(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(0.), a) | (a, Self::Const(0.)) => a,
            (a, b) => Self::Add(Box::new(a), Box::new(b)),
        }
    }
    fn over(self, other: Self) -> Self {
        match other {
            Self::Const(1.) => self,
            Self::Const(-1.) => self.neg(),
            b => Self::Div(Box::new(self), Box::new(b)),
        }
    }
}

/// Hoists leading negation and negative constant factors out of products and
/// quotients so Fourier-signed fluxes such as `2 * (-k)` or `(-k) / 2` keep a
/// positive magnitude on the face and flip the outer scale instead.
fn extract_sign(scalar: Scalar) -> (Scalar, bool) {
    match scalar {
        Scalar::Const(x) if x < 0.0 => (Scalar::Const(-x), true),
        Scalar::Neg(inner) => {
            let (magnitude, flipped) = extract_sign(*inner);
            (magnitude, !flipped)
        }
        Scalar::Mul(a, b) => {
            let (a, flip_a) = extract_sign(*a);
            let (b, flip_b) = extract_sign(*b);
            (a.times(b), flip_a ^ flip_b)
        }
        Scalar::Div(a, b) => {
            let (a, flip_a) = extract_sign(*a);
            let (b, flip_b) = extract_sign(*b);
            (a.over(b), flip_a ^ flip_b)
        }
        other => (other, false),
    }
}

struct Balance<'a, 'src> {
    ctx: &'a Context<'src>,
    axis: Option<usize>,
    derivative: Vec<(usize, Scalar)>,
    source: Scalar,
    terms: Vec<Term>,
}

// Expand aliases before discovering derivative targets. Traversing just
// these operators matches collect() and density() below. An unsupported
// derivative is diagnosed by normalization, never taken as a prescription.
pub(crate) fn derivative_targets(e: &Expr, scalars: &HashSet<&str>, names: &mut HashSet<String>) {
    fn collect<'a>(e: &'a Expr, names: &mut Vec<&'a str>) {
        match &e.kind {
            E::Ident(name) => {
                names.push(name);
            }
            E::Index { base, .. } | E::Unary { expr: base, .. } => collect(base, names),
            E::Binary {
                op: BinOp::Mul | BinOp::Div,
                lhs,
                rhs,
            } => {
                collect(lhs, names);
                collect(rhs, names);
            }
            _ => {}
        }
    }
    match &e.kind {
        E::Partial { var, expr } if var == "t" => {
            // In d/dt(C[0] * T), if T is a scalar field then C[0] must
            // be a prescribed constant. A genuine product of states is
            // still rejected by density() after all targets are known.
            let mut candidates = Vec::new();
            collect(expr, &mut candidates);
            if !candidates.iter().any(|n| scalars.contains(n)) {
                names.extend(candidates.into_iter().map(str::to_owned));
            }
        }
        E::Unary { expr, .. } => derivative_targets(expr, scalars, names),
        E::Binary { lhs, rhs, .. } => {
            derivative_targets(lhs, scalars, names);
            derivative_targets(rhs, scalars, names);
        }
        _ => {}
    }
}

fn derivative(e: &Expr) -> Option<&Expr> {
    match &e.kind {
        E::Partial { var, expr } if var == "t" => Some(expr),
        E::Unary { expr, .. } => derivative(expr),
        E::Binary { lhs, rhs, .. } => derivative(lhs).or_else(|| derivative(rhs)),
        _ => None,
    }
}

pub(crate) fn normalize(
    ctx: &Context<'_>,
    lhs: &Expr,
    rhs: &Expr,
    span: Span,
) -> Result<Vec<Row>, Error> {
    let width = match derivative(lhs).or_else(|| derivative(rhs)) {
        None => 1,
        Some(e) => ctx.width(e)?,
    };
    (0..width)
        .map(|i| normalize_component(ctx, (width > 1).then_some(i), lhs, rhs, span))
        .collect()
}

fn normalize_component(
    ctx: &Context<'_>,
    axis: Option<usize>,
    lhs: &Expr,
    rhs: &Expr,
    span: Span,
) -> Result<Row, Error> {
    let mut balance = Balance {
        ctx,
        axis,
        derivative: Vec::new(),
        source: Scalar::Const(0.),
        terms: Vec::new(),
    };
    balance.collect(lhs, Scalar::Const(-1.))?;
    balance.collect(rhs, Scalar::Const(1.))?;
    if balance.derivative.is_empty() {
        return Err(Error::new(
            span,
            "expected a first-order time derivative of a field",
        ));
    }
    let mut derivative = Vec::new();
    for (field, mass) in balance.derivative {
        let mass = mass.fold(span)?;
        if mass != Scalar::Const(0.) {
            derivative.push((field, mass));
        }
    }
    if derivative.is_empty() {
        return Err(Error::new(span, "time derivative has a zero coefficient"));
    }
    Ok(Row {
        span,
        derivative,
        source: balance.source,
        terms: balance.terms,
    })
}

fn finish(mut balance: Row, field: usize, mass: Scalar) -> Result<Equation, Error> {
    let span = balance.span;
    // A pure transport equation already checks the denominator in its
    // face terms. Do not invent a source 0 / capacity for this case.
    let source = if balance.source == Scalar::Const(0.) && !balance.terms.is_empty() {
        balance.source
    } else {
        balance.source.over(mass.clone()).fold(span)?
    };
    for term in &mut balance.terms {
        let scale = match term {
            Term::Diffusion { scale, .. } | Term::Advection { scale, .. } => scale,
        };
        *scale = scale.clone().over(mass.clone()).fold(span)?;
        if let Term::Diffusion {
            scale: Scalar::Const(x),
            field: id,
            ..
        } = term
            && *id == field
            && *x < 0.0
        {
            return Err(Error::new(span, "backward diffusion is unstable"));
        }
    }
    Ok(Equation {
        field,
        source,
        terms: balance.terms,
    })
}

/// Move only constant factors through the derivative. Treating a time- or
/// state-dependent product as constant would silently discard a chain term.
fn density(s: Scalar, span: Span) -> Result<(usize, Scalar), Error> {
    use Scalar::*;
    match s {
        Field(i) => Ok((i, Const(1.0))),
        Neg(x) => {
            let (i, w) = density(*x, span)?;
            Ok((i, w.neg()))
        }
        Mul(x, y) => {
            let (inner, factor) = match (*x, *y) {
                (Const(v), a) | (a, Const(v)) => (a, v),
                _ => return Err(bad_density(span)),
            };
            let (i, w) = density(inner, span)?;
            Ok((i, w.times(Const(factor))))
        }
        Div(x, y) if matches!(*y, Const(_)) => {
            let (i, w) = density(*x, span)?;
            Ok((i, w.over(*y)))
        }
        _ => Err(bad_density(span)),
    }
}

fn bad_density(span: Span) -> Error {
    Error::new(
        span,
        "expected a scalar field or constant multiple inside the time derivative",
    )
}

fn differential(e: &Expr) -> bool {
    match &e.kind {
        E::Partial { .. }
        | E::Divergence(_)
        | E::Grad(_)
        | E::MaterialDerivative(_)
        | E::Curl(_)
        | E::GradOp => true,
        E::Binary { lhs, rhs, .. } => differential(lhs) || differential(rhs),
        E::Unary { expr, .. } => differential(expr),
        _ => false,
    }
}

impl Balance<'_, '_> {
    fn field(&self, x: &Expr) -> Result<usize, Error> {
        if matches!(x.kind, E::Ident(_) | E::Index { .. })
            && let Scalar::Field(id) = self.ctx.component(x, self.axis)?
        {
            return Ok(id);
        }
        Err(Error::new(
            x.span,
            "expected a cell field or vector component",
        ))
    }

    fn collect(&mut self, e: &Expr, factor: Scalar) -> Result<(), Error> {
        if !differential(e) {
            let source = factor.times(self.ctx.component(e, self.axis)?);
            self.source = std::mem::replace(&mut self.source, Scalar::Const(0.)).plus(source);
            return Ok(());
        }
        match &e.kind {
            E::Partial { var, expr } if var == "t" => {
                let (field, weight) = density(self.ctx.component(expr, self.axis)?, expr.span)?;
                let mass = factor.neg().times(weight);
                if let Some((_, previous)) = self.derivative.iter_mut().find(|(id, _)| *id == field)
                {
                    *previous = std::mem::replace(previous, Scalar::Const(0.)).plus(mass);
                } else {
                    self.derivative.push((field, mass));
                }
            }
            E::Divergence(flux) => self.flux(flux, factor, Scalar::Const(1.))?,
            E::Unary {
                op: op @ (UnaryOp::Neg | UnaryOp::Pos),
                expr,
            } => {
                self.collect(
                    expr,
                    if *op == UnaryOp::Neg {
                        factor.neg()
                    } else {
                        factor
                    },
                )?;
            }
            E::Binary {
                op: op @ (BinOp::Add | BinOp::Sub),
                lhs,
                rhs,
            } => {
                self.collect(lhs, factor.clone())?;
                self.collect(
                    rhs,
                    if *op == BinOp::Sub {
                        factor.neg()
                    } else {
                        factor
                    },
                )?;
            }
            E::Binary {
                op: BinOp::Mul,
                lhs,
                rhs,
            } => {
                let (operator, value) = match (differential(lhs), differential(rhs)) {
                    (true, false) => (lhs, rhs),
                    (false, true) => (rhs, lhs),
                    _ => {
                        return Err(Error::new(
                            e.span,
                            "products of differential operators are unsupported",
                        ));
                    }
                };
                self.collect(operator, factor.times(self.ctx.scalar(value)?))?;
            }
            E::Binary {
                op: BinOp::Div,
                lhs,
                rhs,
            } if !differential(rhs) => {
                self.collect(lhs, factor.over(self.ctx.scalar(rhs)?))?;
            }
            E::Binary {
                op: BinOp::Dot,
                lhs,
                rhs,
            } => {
                let (argument, v) = match (&lhs.kind, &rhs.kind) {
                    (E::Grad(x), _) => (x, rhs),
                    (_, E::Grad(x)) => (x, lhs),
                    _ => {
                        return Err(Error::new(
                            e.span,
                            "expected a velocity dotted with a scalar gradient",
                        ));
                    }
                };
                self.terms.push(Term::Advection {
                    scale: factor.neg(),
                    velocity: self.ctx.vector(v)?,
                    field: self.field(argument)?,
                    conservative: false,
                });
            }
            E::MaterialDerivative(_) => {
                return Err(Error::new(
                    e.span,
                    "write the advection velocity explicitly as ∂u/∂t + v · ∇u",
                ));
            }
            _ => {
                return Err(Error::new(
                    e.span,
                    "unsupported differential expression; expected a first-order time derivative, divergence or advective derivative",
                ));
            }
        }
        Ok(())
    }

    fn flux(&mut self, e: &Expr, scale: Scalar, coefficient: Scalar) -> Result<(), Error> {
        match &e.kind {
            E::Grad(expr) => {
                let field = self.field(expr)?;
                let coefficient = coefficient.fold(e.span)?;
                // A leading minus on the conductivity (including inside a
                // product or quotient such as `2 * (-k)` or `(-k) / 2`)
                // represents the orientation of Fourier's flux. Keep its
                // magnitude on the face.
                let (coefficient, flipped) = extract_sign(coefficient);
                let scale = if flipped { scale.neg() } else { scale };
                self.terms.push(Term::Diffusion {
                    scale,
                    coefficient,
                    field,
                });
            }
            E::Unary {
                op: op @ (UnaryOp::Neg | UnaryOp::Pos),
                expr,
            } => {
                self.flux(
                    expr,
                    if *op == UnaryOp::Neg {
                        scale.neg()
                    } else {
                        scale
                    },
                    coefficient,
                )?;
            }
            E::Binary {
                op: op @ (BinOp::Add | BinOp::Sub),
                lhs,
                rhs,
            } => {
                self.flux(lhs, scale.clone(), coefficient.clone())?;
                self.flux(
                    rhs,
                    if *op == BinOp::Sub {
                        scale.neg()
                    } else {
                        scale
                    },
                    coefficient,
                )?;
            }
            E::Binary {
                op: BinOp::Div,
                lhs,
                rhs,
            } if !differential(rhs) => {
                self.flux(lhs, scale, coefficient.over(self.ctx.scalar(rhs)?))?;
            }
            E::Binary {
                op: BinOp::Mul,
                lhs,
                rhs,
            } => {
                if differential(lhs) || differential(rhs) {
                    let (gradient, multiplier) = if differential(lhs) {
                        (lhs, rhs)
                    } else {
                        (rhs, lhs)
                    };
                    self.flux(
                        gradient,
                        scale,
                        coefficient.times(self.ctx.scalar(multiplier)?),
                    )?;
                } else {
                    // The advected field must remain explicit so reconstruction
                    // takes the upstream value, never the arithmetic average.
                    for (q, v) in [(rhs, lhs), (lhs, rhs)] {
                        if let Ok(field) = self.field(q)
                            && let Ok(mut velocity) = self.ctx.vector(v)
                        {
                            for component in &mut velocity {
                                *component =
                                    coefficient.clone().times(component.clone()).fold(e.span)?;
                            }
                            self.terms.push(Term::Advection {
                                scale: scale.neg(),
                                velocity,
                                field,
                                conservative: true,
                            });
                            return Ok(());
                        }
                    }
                    for (multiplier, inner) in [(lhs, rhs), (rhs, lhs)] {
                        if let Ok(c) = self.ctx.scalar(multiplier) {
                            return self.flux(inner, scale, coefficient.times(c));
                        }
                    }
                    return Err(bad_flux(e));
                }
            }
            _ => return Err(bad_flux(e)),
        }
        Ok(())
    }
}

fn bad_flux(e: &Expr) -> Error {
    Error::new(
        e.span,
        "unsupported flux; use a scalar gradient times a coefficient or a velocity times a scalar field",
    )
}
