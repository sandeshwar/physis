//! Canonical simplification of symbolic terms.
//!
//! [`simplify`] folds literal arithmetic through [`physis_core::Quantity`],
//! removes the additive and multiplicative identities, flattens nested sums
//! and products into a canonical order so that structurally equal terms
//! compare equal, and distributes scalar factors over sums. It also applies
//! the exact exterior-derivative identities: `∇ × (∇f) ≡ 0` and
//! `∇ · (∇ × F) ≡ 0` collapse to a typed zero.
//!
//! The pass never fails: a rewrite that cannot be typed (for example a sum of
//! incompatible dimensions during folding) is simply left unfolded.

use physis_core::{Dimension, Quantity, Rational};

use crate::Diagnostic;
use crate::calculus::diagnostic;
use crate::calculus::term::{Form, Frame, Statics, Term, TermKind, per_square_length};

/// The zero term produced by `grad(grad(f))`.
///
/// `grad` and `curl` are both realizations of the exterior derivative `d`, so
/// two consecutive applications annihilate the term (`d ∘ d = 0`). The
/// antisymmetric part of a twice-differentiated potential is the zero 2-form;
/// the result carries the dimension of `operand / m²`.
pub fn grad_of_grad(operand: &Term) -> Term {
    Term::zero(
        per_square_length(operand.dimension()),
        Form::Face,
        operand.frame(),
    )
}

/// The zero term produced by `curl(grad(f))`, with dimension `f / m²`.
pub fn curl_of_grad(operand: &Term) -> Term {
    Term::zero(
        per_square_length(operand.dimension()),
        Form::Face,
        operand.frame(),
    )
}

/// The zero term produced by `div(curl(v))`, with dimension `v / m²`.
pub fn div_of_curl(operand: &Term) -> Term {
    Term::zero(
        per_square_length(operand.dimension()),
        Form::Cell,
        operand.frame(),
    )
}

/// Rewrites `term` into its canonical form.
///
/// The result is stable: simplifying a simplified term yields the same term.
pub fn simplify(term: &Term) -> Term {
    simplify_at(term, 0)
}

const MAX_DEPTH: usize = 96;

fn simplify_at(term: &Term, depth: usize) -> Term {
    if depth >= MAX_DEPTH {
        return term.clone();
    }
    let inner = depth + 1;
    match &term.kind {
        TermKind::Constant(_)
        | TermKind::Vector(..)
        | TermKind::Symbol(_)
        | TermKind::Zero
        | TermKind::GradOp => term.clone(),
        TermKind::Neg(operand) => {
            let operand = simplify_at(operand, inner);
            match &operand.kind {
                TermKind::Zero => operand.clone(),
                TermKind::Neg(was) => was.as_ref().clone(),
                TermKind::Constant(quantity) => {
                    Term::constant(Quantity::new(-quantity.value(), quantity.unit().clone()))
                }
                _ => Term::from_parts(TermKind::Neg(Box::new(operand)), term.statics()),
            }
        }
        TermKind::Sum(terms) => {
            let simplified = terms.iter().map(|term| simplify_at(term, inner)).collect();
            simplify_sum(simplified, term.statics())
        }
        TermKind::Product(factors) => {
            let simplified = factors
                .iter()
                .map(|factor| simplify_at(factor, inner))
                .collect();
            simplify_product(simplified, term.statics(), depth)
        }
        TermKind::Quotient(lhs, rhs) => {
            let lhs = simplify_at(lhs, inner);
            let rhs = simplify_at(rhs, inner);
            simplify_quotient(lhs, rhs, term, depth)
        }
        TermKind::Modulo(lhs, rhs) => simplify_modulo(lhs, rhs, inner, term),
        TermKind::Power(base, exponent) => {
            let base = simplify_at(base, inner);
            simplify_power(base, *exponent, term, depth)
        }
        TermKind::Dot(lhs, rhs) => {
            let lhs = simplify_at(lhs, inner);
            let rhs = simplify_at(rhs, inner);
            if lhs.is_zero() || rhs.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            if let (TermKind::Constant(a), TermKind::Constant(b)) = (&lhs.kind, &rhs.kind)
                && lhs.form() == Form::Point
                && rhs.form() == Form::Point
                && let Ok(product) = a.mul(b)
            {
                return Term::constant(product);
            }
            Term::from_parts(TermKind::Dot(Box::new(lhs), Box::new(rhs)), term.statics())
        }
        TermKind::Cross(lhs, rhs) => {
            let lhs = simplify_at(lhs, inner);
            let rhs = simplify_at(rhs, inner);
            if lhs.is_zero() || rhs.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            Term::from_parts(
                TermKind::Cross(Box::new(lhs), Box::new(rhs)),
                term.statics(),
            )
        }
        TermKind::Gradient(operand) => {
            let operand = simplify_at(operand, inner);
            if operand.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            Term::from_parts(TermKind::Gradient(Box::new(operand)), term.statics())
        }
        TermKind::Divergence(operand) => {
            let operand = simplify_at(operand, inner);
            if operand.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            if let TermKind::Curl(source) = &operand.kind {
                return div_of_curl(source);
            }
            Term::from_parts(TermKind::Divergence(Box::new(operand)), term.statics())
        }
        TermKind::Curl(operand) => {
            let operand = simplify_at(operand, inner);
            if operand.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            if let TermKind::Gradient(source) = &operand.kind {
                return curl_of_grad(source);
            }
            Term::from_parts(TermKind::Curl(Box::new(operand)), term.statics())
        }
        TermKind::Partial { var, expr } => {
            let expr = simplify_at(expr, inner);
            if expr.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            Term::from_parts(
                TermKind::Partial {
                    var: var.clone(),
                    expr: Box::new(expr),
                },
                term.statics(),
            )
        }
        TermKind::MaterialDerivative(operand) => {
            let operand = simplify_at(operand, inner);
            if operand.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            Term::from_parts(
                TermKind::MaterialDerivative(Box::new(operand)),
                term.statics(),
            )
        }
        TermKind::FrameConversion { target, expr } => {
            simplify_frame_conversion(term, *target, expr, inner)
        }
        TermKind::Restrict { expr, surface } => {
            let expr = simplify_at(expr, inner);
            Term::from_parts(
                TermKind::Restrict {
                    expr: Box::new(expr),
                    surface: surface.clone(),
                },
                term.statics(),
            )
        }
        TermKind::Integral {
            surface,
            integrand,
            measure,
        } => {
            let integrand = simplify_at(integrand, inner);
            if integrand.is_zero() {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            Term::from_parts(
                TermKind::Integral {
                    surface: surface.clone(),
                    integrand: Box::new(integrand),
                    measure: measure.clone(),
                },
                term.statics(),
            )
        }
        TermKind::Transpose(operand) => {
            let operand = simplify_at(operand, inner);
            match &operand.kind {
                TermKind::Transpose(inner) => inner.as_ref().clone(),
                _ => Term::from_parts(TermKind::Transpose(Box::new(operand)), term.statics()),
            }
        }
        TermKind::Magnitude(operand) => {
            let operand = simplify_at(operand, inner);
            Term::from_parts(TermKind::Magnitude(Box::new(operand)), term.statics())
        }
        TermKind::Index { base, index } => simplify_index(base, index, inner, term),
        TermKind::Apply { function, args } => {
            let args = args
                .iter()
                .map(|arg| simplify_at(arg, inner))
                .collect::<Vec<_>>();
            if matches!(
                function.as_str(),
                "sin" | "tanh" | "atan" | "erf" | "min" | "max"
            ) && args.iter().all(Term::is_zero)
            {
                return Term::zero(term.dimension(), term.form(), term.frame());
            }
            let folded = Term::apply(function, args.clone())
                .unwrap_or_else(|_| Term::from_parts(term.kind.clone(), term.statics()));
            if folded.kind == term.kind {
                folded
            } else {
                simplify_at(&folded, inner)
            }
        }
    }
}

fn simplify_modulo(lhs: &Term, rhs: &Term, inner: usize, term: &Term) -> Term {
    let lhs = simplify_at(lhs, inner);
    let rhs = simplify_at(rhs, inner);
    if lhs.is_zero() {
        return Term::zero(term.dimension(), term.form(), term.frame());
    }
    if let (TermKind::Constant(a), TermKind::Constant(b)) = (&lhs.kind, &rhs.kind)
        && b.value() != 0.0
    {
        return Term::number(a.value() % b.value());
    }
    Term::from_parts(
        TermKind::Modulo(Box::new(lhs), Box::new(rhs)),
        term.statics(),
    )
}

fn simplify_index(base: &Term, index: &Term, inner: usize, term: &Term) -> Term {
    let base = simplify_at(base, inner);
    let index = simplify_at(index, inner);
    if let TermKind::Vector(components, unit) = &base.kind
        && let TermKind::Constant(position) = &index.kind
        && position.value().fract() == 0.0
        && position.value() >= 0.0
        && let Some(component) = components.get(position.value() as usize)
    {
        return Term::constant(Quantity::new(*component, unit.clone()));
    }
    Term::from_parts(
        TermKind::Index {
            base: Box::new(base),
            index: Box::new(index),
        },
        term.statics(),
    )
}

#[inline(never)]
fn simplify_frame_conversion(term: &Term, target: Frame, expr: &Term, depth: usize) -> Term {
    let expr = simplify_at(expr, depth);
    if expr.is_zero() {
        return Term::zero(term.dimension(), term.form(), term.frame());
    }
    Term::from_parts(
        TermKind::FrameConversion {
            target,
            expr: Box::new(expr),
        },
        term.statics(),
    )
}

fn simplify_sum(terms: Vec<Term>, statics: Statics) -> Term {
    let mut flat = Vec::with_capacity(terms.len());
    for term in terms {
        match term.kind {
            TermKind::Sum(nested) => flat.extend(nested),
            _ => flat.push(term),
        }
    }
    let mut constant: Option<Quantity> = None;
    let mut rest = Vec::with_capacity(flat.len());
    for term in flat {
        if term.is_zero() {
            continue;
        }
        if let TermKind::Constant(quantity) = &term.kind {
            constant = Some(match constant.take() {
                None => quantity.clone(),
                Some(total) => match total.add(quantity) {
                    Ok(sum) => sum,
                    Err(_) => {
                        rest.push(Term::constant(total));
                        quantity.clone()
                    }
                },
            });
            continue;
        }
        rest.push(term);
    }
    if let Some(total) = constant
        && total.value() != 0.0
    {
        rest.push(Term::constant(total));
    }
    match rest.len() {
        0 => Term::zero(statics.dimension, statics.form, statics.frame),
        1 => rest.remove(0),
        _ => {
            sort_terms(&mut rest);
            Term::from_parts(TermKind::Sum(rest), statics)
        }
    }
}

fn simplify_product(factors: Vec<Term>, statics: Statics, depth: usize) -> Term {
    let mut flat = Vec::with_capacity(factors.len());
    for factor in factors {
        match factor.kind {
            TermKind::Product(nested) => flat.extend(nested),
            _ => flat.push(factor),
        }
    }
    if flat.iter().any(Term::is_zero) {
        return Term::zero(statics.dimension, statics.form, statics.frame);
    }
    let mut constant: Option<Quantity> = None;
    let mut rest = Vec::with_capacity(flat.len());
    for factor in flat {
        if let TermKind::Constant(quantity) = &factor.kind {
            if *quantity.dimension() == Dimension::dimensionless() && quantity.value() == 1.0 {
                continue;
            }
            constant = Some(match constant.take() {
                None => quantity.clone(),
                Some(total) => match total.mul(quantity) {
                    Ok(product) => product,
                    Err(_) => {
                        rest.push(Term::constant(total));
                        quantity.clone()
                    }
                },
            });
            continue;
        }
        rest.push(factor);
    }
    if let Some(total) = constant {
        rest.push(Term::constant(total));
    }

    if let Some(index) = rest
        .iter()
        .position(|term| matches!(term.kind, TermKind::Sum(_)))
    {
        let scalars_only = rest
            .iter()
            .enumerate()
            .all(|(position, term)| position == index || term.form() == Form::Point);
        let others = rest
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != index)
            .map(|(_, term)| term.clone())
            .collect::<Vec<_>>();
        if scalars_only
            && !others
                .iter()
                .any(|term| matches!(term.kind, TermKind::Sum(_)))
            && let Some(base) = product_of(&others)
            && let Ok(distributed) = distribute(rest[index].clone(), &base)
        {
            return simplify_at(&distributed, depth + 1);
        }
    }

    match rest.len() {
        0 => Term::number(1.0),
        1 => rest.remove(0),
        _ => {
            sort_terms(&mut rest);
            Term::from_parts(TermKind::Product(rest), statics)
        }
    }
}

fn product_of(terms: &[Term]) -> Option<Term> {
    let mut product = Term::number(1.0);
    for term in terms {
        product = product.mul(term.clone()).ok()?;
    }
    Some(product)
}

fn distribute(sum: Term, base: &Term) -> Result<Term, Diagnostic> {
    let TermKind::Sum(terms) = sum.kind else {
        return base.clone().mul(sum);
    };
    let mut total: Option<Term> = None;
    for term in terms {
        let product = base.clone().mul(term)?;
        total = Some(match total {
            None => product,
            Some(accumulated) => accumulated.add(product)?,
        });
    }
    total.ok_or_else(|| diagnostic("cannot distribute over an empty sum"))
}

fn simplify_quotient(lhs: Term, rhs: Term, term: &Term, depth: usize) -> Term {
    if rhs.is_zero() {
        return Term::from_parts(
            TermKind::Quotient(Box::new(lhs), Box::new(rhs)),
            term.statics(),
        );
    }
    if let (TermKind::Constant(a), TermKind::Constant(b)) = (&lhs.kind, &rhs.kind)
        && let Ok(quotient) = a.div(b)
    {
        return Term::constant(quotient);
    }
    if lhs.is_zero() {
        return Term::zero(term.dimension(), term.form(), term.frame());
    }
    if rhs.form() == Form::Point
        && let Ok(inverse) = rhs.clone().pow(Rational::integer(-1))
        && let Ok(product) = lhs.clone().mul(inverse)
    {
        return simplify_at(&product, depth + 1);
    }
    Term::from_parts(
        TermKind::Quotient(Box::new(lhs), Box::new(rhs)),
        term.statics(),
    )
}

fn simplify_power(base: Term, exponent: Rational, term: &Term, depth: usize) -> Term {
    if exponent.is_one() {
        return base;
    }
    if exponent.is_zero() {
        return Term::number(1.0);
    }
    if let TermKind::Constant(quantity) = &base.kind
        && let Ok(powered) = quantity.pow(exponent)
    {
        return Term::constant(powered);
    }
    if base.is_zero() && exponent > Rational::zero() {
        return Term::zero(term.dimension(), term.form(), term.frame());
    }
    let nested = match &base.kind {
        TermKind::Power(inner, inner_exponent) => Some((inner.as_ref().clone(), *inner_exponent)),
        _ => None,
    };
    // `(x²)^(1/2)` is `|x|`, not `x`: an even power loses the sign, and only an
    // even or an outer integer power may be merged with it.
    let even = |power: Rational| power.numerator() % 2 == 0;
    if let Some((inner, inner_exponent)) = nested
        && let Some(product) = inner_exponent.mul(exponent)
        && (exponent.is_integer() || !even(inner_exponent) || even(product))
        && let Ok(powered) = inner.pow(product)
    {
        return simplify_at(&powered, depth + 1);
    }
    Term::from_parts(TermKind::Power(Box::new(base), exponent), term.statics())
}

fn canonical_key(term: &Term) -> (u8, String) {
    let rank = match term.kind {
        TermKind::Constant(_) | TermKind::Vector(..) | TermKind::Zero => 0,
        TermKind::Symbol(_) => 1,
        _ => 2,
    };
    (rank, term.to_string())
}

fn sort_terms(terms: &mut [Term]) {
    terms.sort_by_cached_key(canonical_key);
}

#[cfg(test)]
mod tests {
    use super::{curl_of_grad, div_of_curl, simplify};
    use crate::calculus::term::{Form, Frame, Statics, Term};
    use physis_core::{Base, Dimension, Quantity, Rational, parse_unit};

    fn scalar(name: &str, unit: &str, frame: Frame) -> Term {
        Term::symbol(
            name,
            Statics::new(
                *parse_unit(unit).unwrap().dimension(),
                Form::Point,
                Some(frame),
            ),
        )
    }

    fn vector(name: &str, unit: &str, form: Form) -> Term {
        Term::symbol(
            name,
            Statics::new(*parse_unit(unit).unwrap().dimension(), form, None),
        )
    }

    #[test]
    fn identities_collapse_to_typed_zero() {
        let field = scalar("f", "K", Frame::Eulerian);
        let curl_grad = field.clone().grad().unwrap().curl().unwrap();
        let simplified = simplify(&curl_grad);
        assert!(simplified.is_zero());
        assert_eq!(simplified.form(), Form::Face);
        assert_eq!(
            simplified.dimension(),
            *parse_unit("K/m²").unwrap().dimension()
        );

        let flow = vector("v", "m/s", Form::Edge);
        let div_curl = flow.clone().curl().unwrap().divergence().unwrap();
        let simplified = simplify(&div_curl);
        assert!(simplified.is_zero());
        assert_eq!(simplified.form(), Form::Cell);
        assert_eq!(
            simplified.dimension(),
            *parse_unit("1/(m*s)").unwrap().dimension()
        );

        assert_eq!(simplify(&div_curl), div_of_curl(&flow));
        assert_eq!(
            simplify(&field.clone().grad().unwrap().curl().unwrap()),
            curl_of_grad(&field.clone().neg().neg())
        );
    }

    #[test]
    fn identities_are_functions_of_the_operand() {
        let field = scalar("f", "K", Frame::Eulerian);
        let zero = curl_of_grad(&field);
        assert!(zero.is_zero());
        assert_eq!(zero.frame(), Some(Frame::Eulerian));
        let flow = vector("v", "m/s", Form::Edge);
        assert_eq!(
            div_of_curl(&flow).dimension(),
            *parse_unit("1/(m*s)").unwrap().dimension()
        );
    }

    #[test]
    fn identities_are_not_applied_across_other_operators() {
        let field = scalar("f", "K", Frame::Eulerian);
        let gradient = field.grad().unwrap();
        assert_eq!(simplify(&gradient), gradient);
    }

    #[test]
    fn constants_fold_through_quantities() {
        let metres = Term::constant(Quantity::new(2.0, parse_unit("m").unwrap()));
        let centimetres = Term::constant(Quantity::new(30.0, parse_unit("cm").unwrap()));
        let sum = metres.add(centimetres).expect("compatible lengths");
        let simplified = simplify(&sum);
        match simplified.kind() {
            crate::calculus::term::TermKind::Constant(quantity) => {
                assert!((quantity.value() - 2.3).abs() < 1e-12);
                assert_eq!(quantity.unit().symbol(), "m");
            }
            other => panic!("expected a folded constant, found {other:?}"),
        }
    }

    #[test]
    fn identities_are_removed() {
        let field = scalar("T", "K", Frame::Eulerian);
        let zero = Term::constant(Quantity::new(0.0, parse_unit("K").unwrap()));
        let sum = zero.add(field.clone()).expect("K + K");
        assert_eq!(simplify(&sum), field);

        let one = Term::number(1.0);
        let product = one.mul(field.clone()).expect("1 * K");
        assert_eq!(simplify(&product), field);
    }

    #[test]
    fn sums_and_products_canonicalise() {
        let a = scalar("a", "K", Frame::Eulerian);
        let b = scalar("b", "K", Frame::Eulerian);
        let left = simplify(&a.clone().add(b.clone()).expect("K + K"));
        let right = simplify(&b.add(a).expect("K + K"));
        assert_eq!(left, right);

        let x = scalar("x", "K", Frame::Eulerian);
        let y = scalar("y", "K", Frame::Eulerian);
        let product = simplify(&x.clone().mul(y.clone()).expect("K * K"));
        let reversed = simplify(&y.mul(x).expect("K * K"));
        assert_eq!(product, reversed);
    }

    #[test]
    fn nested_sums_flatten() {
        let a = scalar("a", "K", Frame::Eulerian);
        let b = scalar("b", "K", Frame::Eulerian);
        let c = scalar("c", "K", Frame::Eulerian);
        let nested = a.add(b).expect("K + K").add(c).expect("K + K");
        let simplified = simplify(&nested);
        match simplified.kind() {
            crate::calculus::term::TermKind::Sum(terms) => assert_eq!(terms.len(), 3),
            other => panic!("expected a flat sum, found {other:?}"),
        }
    }

    #[test]
    fn scalars_distribute_over_sums() {
        let a = scalar("a", "K", Frame::Eulerian);
        let b = scalar("b", "K", Frame::Eulerian);
        let weight = Term::constant(Quantity::new(2.0, parse_unit("J/K").unwrap()));
        let inner = a.add(b).expect("K + K");
        let distributed = simplify(&weight.mul(inner).expect("J/K * K"));
        match distributed.kind() {
            crate::calculus::term::TermKind::Sum(terms) => {
                assert_eq!(terms.len(), 2);
                for term in terms {
                    assert!(matches!(
                        term.kind(),
                        crate::calculus::term::TermKind::Product(_)
                    ));
                }
            }
            other => panic!("expected a distributed sum, found {other:?}"),
        }
    }

    #[test]
    fn double_negation_cancels() {
        let field = scalar("T", "K", Frame::Eulerian);
        let doubled = field.clone().neg().neg();
        assert_eq!(simplify(&doubled), field);
    }

    #[test]
    fn simplification_is_idempotent() {
        let field = scalar("T", "K", Frame::Eulerian);
        let expression = Term::constant(Quantity::new(3.0, parse_unit("J/K").unwrap()))
            .mul(field.clone().add(field).expect("K + K"))
            .expect("J/K * K");
        let once = simplify(&expression);
        assert_eq!(once, simplify(&once));
    }

    #[test]
    fn nested_powers_merge_only_when_the_sign_survives() {
        let field = scalar("T", "K", Frame::Eulerian);
        let nested = |first: Rational, second: Rational| {
            simplify(&field.clone().pow(first).unwrap().pow(second).unwrap())
        };
        let half = Rational::new(1, 2).unwrap();
        let [two, four] = [2, 4].map(Rational::integer);
        // The square root of a square is the magnitude of a negative field.
        assert_ne!(nested(two, half), field);
        assert_eq!(nested(half, two), field);
        assert_eq!(
            nested(four, half),
            simplify(&field.clone().pow(two).unwrap())
        );
        assert_eq!(
            nested(two, two),
            simplify(&field.clone().pow(four).unwrap())
        );
    }

    #[test]
    fn powers_scale_dimensions() {
        let velocity = vector("v", "m/s", Form::Edge);
        let squared = velocity.pow(Rational::integer(2));
        assert!(squared.is_err(), "pow of an Edge by two is not supported");

        let length = Term::constant(Quantity::new(3.0, parse_unit("m").unwrap()));
        let squared = simplify(&length.pow(Rational::integer(2)).expect("m^2"));
        assert_eq!(
            squared.dimension(),
            Dimension::base(Base::Length)
                .pow(Rational::integer(2))
                .unwrap()
        );
    }
}
