//! Typed checks for declaration attributes and material/species bindings.
//!
//! Domain attributes that carry a known meaning have a fixed shape and
//! dimension: `adaptive` is a positive, increasing range of lengths and
//! `inflow` is a positive velocity (`box` is owned by
//! [`super::geometry`]). Known material and species bindings similarly carry a
//! dimension, so a value written with the wrong unit is diagnosed here rather
//! than being carried into lowering. Unknown attribute and binding names stay
//! uninterpreted so the language keeps its extensible declaration form.

use physis_core::{Base, Dimension, Rational, parse_unit};
use physis_syntax::Span;
use physis_syntax::ast::{
    BinOp, Binding, Domain, Expr, ExprKind, Material, Reaction, Species, UnaryOp,
};

use crate::check::world::error;
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// A named binding or attribute with a fixed dimension, and the unit text used
/// to spell the requirement in diagnostics.
struct TypedName {
    name: &'static str,
    unit: &'static str,
}

const MATERIAL_BINDINGS: &[TypedName] = &[
    TypedName {
        name: "rho",
        unit: "kg/m^3",
    },
    TypedName {
        name: "rho0",
        unit: "kg/m^3",
    },
    TypedName {
        name: "mu",
        unit: "Pa*s",
    },
    TypedName {
        name: "cp",
        unit: "J/(kg*K)",
    },
    TypedName {
        name: "k",
        unit: "W/(m*K)",
    },
    TypedName {
        name: "beta",
        unit: "1/K",
    },
    TypedName {
        name: "T_ref",
        unit: "K",
    },
    TypedName {
        name: "E",
        unit: "Pa",
    },
    TypedName {
        name: "nu",
        unit: "1",
    },
];

const SPECIES_BINDINGS: &[TypedName] = &[
    TypedName {
        name: "D",
        unit: "m^2/s",
    },
    TypedName {
        name: "charge",
        unit: "1",
    },
    TypedName {
        name: "atoms",
        unit: "1",
    },
];

const REACTION_BINDINGS: &[TypedName] = &[TypedName {
    name: "activation_energy",
    unit: "J/mol",
}];

/// Semantic errors found while evaluating one value expression.
struct ValueError {
    kind: ValueErrorKind,
    /// The offending sub-expression when the checker narrowed it down.
    span: Option<Span>,
}

impl ValueError {
    fn new(kind: ValueErrorKind) -> Self {
        Self { kind, span: None }
    }
}

/// The category of a [`ValueError`].
enum ValueErrorKind {
    /// The unit text does not parse.
    UnitNotParseable(String),
    /// Two operands of an arithmetic expression disagree.
    Dimensional(String),
    /// The expression is not a scalar value.
    Shape(String),
}

/// Checks the known attributes of a domain.
///
/// `box` is checked by the geometry pass, which also owns the domain's
/// coordinate unit and axis count.
pub(crate) fn check_domain_attributes(domain: &Domain) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    for attribute in &domain.attributes {
        match attribute.name.as_str() {
            "adaptive" => check_adaptive(domain, &attribute.value, &mut diagnostics),
            "inflow" => check_inflow(domain, &attribute.value, &mut diagnostics),
            _ => {}
        }
    }
    diagnostics
}

/// Checks that the known bindings of a material match their dimensions.
pub(crate) fn check_material(material: &Material) -> Vec<CheckDiagnostic> {
    check_bindings(&material.name, &material.entries, MATERIAL_BINDINGS)
}

/// Checks that the known bindings of a species declaration match their
/// dimensions.
pub(crate) fn check_species(species: &Species) -> Vec<CheckDiagnostic> {
    check_bindings(&species.name, &species.entries, SPECIES_BINDINGS)
}

/// Checks that the known bindings of a reaction declaration match their
/// dimensions.
pub(crate) fn check_reaction(reaction: &Reaction) -> Vec<CheckDiagnostic> {
    check_bindings(&reaction.name, &reaction.entries, REACTION_BINDINGS)
}

fn check_bindings(
    declaration: &str,
    bindings: &[Binding],
    known: &[TypedName],
) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    for binding in bindings {
        let Some(spec) = known.iter().find(|spec| spec.name == binding.name) else {
            continue;
        };
        let expected = parse_unit(spec.unit).expect("declared binding units are valid");
        match expression_dimension(&binding.value) {
            Ok(Some(found)) if found != *expected.dimension() => {
                let mut diagnostic = error(
                    declaration,
                    DiagnosticKind::BindingDimension {
                        binding: binding.name.clone(),
                        expected: *expected.dimension(),
                        found,
                    },
                    format!(
                        "binding `{}` has dimension `{found}` but needs a `{}` quantity",
                        binding.name, spec.unit
                    ),
                );
                diagnostic.fill_span(binding.value.span);
                diagnostics.push(diagnostic);
            }
            Ok(_) => {}
            Err(problem) => report_value_error(
                declaration,
                &format!("binding `{}`", binding.name),
                problem,
                &mut diagnostics,
            ),
        }
    }
    diagnostics
}

fn check_adaptive(domain: &Domain, value: &Expr, diagnostics: &mut Vec<CheckDiagnostic>) {
    let ExprKind::Binary {
        op: BinOp::Range,
        lhs,
        rhs,
    } = &value.kind
    else {
        diagnostics.push(attribute_error(
            domain,
            "adaptive",
            "must be a length range, e.g. `2mm..5cm`",
        ));
        return;
    };
    let Some(low) = range_endpoint(domain, "adaptive", lhs, diagnostics) else {
        return;
    };
    let Some(high) = range_endpoint(domain, "adaptive", rhs, diagnostics) else {
        return;
    };
    if low <= 0.0 {
        diagnostics.push(attribute_error(
            domain,
            "adaptive",
            "range endpoints must be positive, e.g. `2mm..5cm`",
        ));
    } else if high < low {
        diagnostics.push(attribute_error(
            domain,
            "adaptive",
            "range endpoints must increase, e.g. `2mm..5cm`",
        ));
    }
}

fn check_inflow(domain: &Domain, value: &Expr, diagnostics: &mut Vec<CheckDiagnostic>) {
    let expected = parse_unit("m/s").expect("the velocity unit is valid");
    match expression_dimension(value) {
        Ok(Some(found)) if found != *expected.dimension() => {
            let mut diagnostic = error(
                &domain.name,
                DiagnosticKind::DimensionMismatch {
                    left: *expected.dimension(),
                    right: found,
                },
                format!(
                    "the `inflow` of `{}` has dimension `{found}`; expected a velocity (`m/s`)",
                    domain.name
                ),
            );
            diagnostic.fill_span(value.span);
            diagnostics.push(diagnostic);
        }
        Ok(_) => {
            if let Some(speed) = si_magnitude(value)
                && !(speed.is_finite() && speed > 0.0)
            {
                diagnostics.push(attribute_error(
                    domain,
                    "inflow",
                    "speed must be positive, e.g. `0.1<m/s>`",
                ));
            }
        }
        Err(problem) => {
            report_value_error(&domain.name, "attribute `inflow`", problem, diagnostics)
        }
    }
}

/// Evaluates one endpoint of a range, requiring a length.
fn range_endpoint(
    domain: &Domain,
    attribute: &str,
    expr: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> Option<f64> {
    let length = Dimension::base(Base::Length);
    match expression_dimension(expr) {
        Ok(Some(found)) if found != length => {
            let mut diagnostic = error(
                &domain.name,
                DiagnosticKind::DimensionMismatch {
                    left: length,
                    right: found,
                },
                format!(
                    "the `{attribute}` range of `{}` has dimension `{found}`; expected a length (`m`)",
                    domain.name
                ),
            );
            diagnostic.fill_span(expr.span);
            diagnostics.push(diagnostic);
            None
        }
        Ok(_) => si_magnitude(expr),
        Err(problem) => {
            report_value_error(
                &domain.name,
                &format!("attribute `{attribute}`"),
                problem,
                diagnostics,
            );
            None
        }
    }
}

fn report_value_error(
    declaration: &str,
    construct: &str,
    problem: ValueError,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let mut diagnostic = match problem.kind {
        ValueErrorKind::UnitNotParseable(unit) => error(
            declaration,
            DiagnosticKind::UnitNotParseable { unit: unit.clone() },
            format!("{construct} has an unparseable unit `{unit}`"),
        ),
        ValueErrorKind::Dimensional(detail) => error(
            declaration,
            DiagnosticKind::Dimensional {
                detail: detail.clone(),
            },
            format!("{construct} is dimensionally invalid: {detail}"),
        ),
        ValueErrorKind::Shape(detail) => error(
            declaration,
            DiagnosticKind::Dimensional {
                detail: detail.clone(),
            },
            format!("{construct} {detail}"),
        ),
    };
    if let Some(span) = problem.span {
        diagnostic.fill_span(span);
    }
    diagnostics.push(diagnostic);
}

fn attribute_error(domain: &Domain, attribute: &str, detail: impl Into<String>) -> CheckDiagnostic {
    let detail = detail.into();
    error(
        &domain.name,
        DiagnosticKind::DomainAttribute {
            attribute: attribute.to_string(),
            detail: detail.clone(),
        },
        format!("`{attribute}` {detail}"),
    )
}

/// The dimension of a scalar value expression, or `None` when it depends on a
/// name the checker does not type.
fn expression_dimension(expr: &Expr) -> Result<Option<Dimension>, ValueError> {
    let result = match &expr.kind {
        ExprKind::Number(_) => Ok(Some(Dimension::dimensionless())),
        ExprKind::Quantity { value, unit } => {
            if matches!(&value.kind, ExprKind::Tuple(_)) {
                return Err(ValueError::new(ValueErrorKind::Shape(
                    "must be a scalar quantity, not a vector".to_string(),
                )));
            }
            let unit = parse_unit(&unit.text).map_err(|_| {
                ValueError::new(ValueErrorKind::UnitNotParseable(unit.text.clone()))
            })?;
            Ok(Some(*unit.dimension()))
        }
        ExprKind::Unary {
            op: UnaryOp::Neg | UnaryOp::Pos,
            expr,
        } => expression_dimension(expr),
        ExprKind::Unary { .. } => Err(ValueError::new(ValueErrorKind::Shape(
            "must be a numeric scalar".to_string(),
        ))),
        ExprKind::Binary { op, lhs, rhs } => binary_dimension(*op, lhs, rhs),
        ExprKind::Ident(_) | ExprKind::Call { .. } | ExprKind::Member { .. } => Ok(None),
        _ => Ok(None),
    };
    result.map_err(|mut error| {
        if error.span.is_none() {
            error.span = Some(expr.span);
        }
        error
    })
}

fn binary_dimension(op: BinOp, lhs: &Expr, rhs: &Expr) -> Result<Option<Dimension>, ValueError> {
    match op {
        BinOp::Add | BinOp::Sub => {
            let left = expression_dimension(lhs)?;
            let right = expression_dimension(rhs)?;
            match (left, right) {
                (Some(left), Some(right)) if left != right => Err(ValueError::new(
                    ValueErrorKind::Dimensional(format!("cannot combine `{left}` and `{right}`")),
                )),
                (Some(dimension), _) | (None, Some(dimension)) => Ok(Some(dimension)),
                (None, None) => Ok(None),
            }
        }
        BinOp::Mul | BinOp::Div | BinOp::Pow => {
            let Some(left) = expression_dimension(lhs)? else {
                return Ok(None);
            };
            let dimension = match op {
                BinOp::Mul | BinOp::Div => {
                    let Some(right) = expression_dimension(rhs)? else {
                        return Ok(None);
                    };
                    if op == BinOp::Mul {
                        left.mul(&right)
                    } else {
                        left.div(&right)
                    }
                }
                _ => {
                    let Some(exponent) = rational_exponent(rhs) else {
                        return Ok(None);
                    };
                    left.pow(exponent)
                }
            };
            Ok(dimension)
        }
        BinOp::Range => Err(ValueError::new(ValueErrorKind::Shape(
            "must be a scalar value, not a range".to_string(),
        ))),
        _ => Ok(None),
    }
}

fn rational_exponent(expr: &Expr) -> Option<Rational> {
    match &expr.kind {
        ExprKind::Number(text) => text
            .parse::<i64>()
            .ok()
            .and_then(|value| Rational::new(value, 1)),
        ExprKind::Binary {
            op: BinOp::Div,
            lhs,
            rhs,
        } => {
            let ExprKind::Number(numerator) = &lhs.kind else {
                return None;
            };
            let ExprKind::Number(denominator) = &rhs.kind else {
                return None;
            };
            Rational::new(numerator.parse().ok()?, denominator.parse().ok()?)
        }
        _ => None,
    }
}

/// A literal quantity's magnitude in SI units, when it is a literal.
fn si_magnitude(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => si_magnitude(expr).map(|value| -value),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => si_magnitude(expr),
        ExprKind::Quantity { value, unit } => {
            let scale = parse_unit(&unit.text).ok()?.scale();
            numeric_value(value).map(|value| value * scale)
        }
        _ => None,
    }
}

fn numeric_value(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => numeric_value(expr).map(|value| -value),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => numeric_value(expr),
        _ => None,
    }
}
