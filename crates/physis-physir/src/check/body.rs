//! Typed checks for the known properties of `body` declarations.
//!
//! A body property either has a fixed dimension (`gravity` in `m/s^2`, `vel`
//! in `m/s`, stresses in `Pa`, fracture energy in `J/m^2`, lengths as `pos`,
//! `spacing` or `size`, and dimensionless `max_stretch`) or names a declared
//! entity (`fluid` names a material, `load_axis` is one of `x`, `y` or `z`).
//! `shape` and `pos` geometry is owned by [`super::balance`]; unknown properties
//! stay uninterpreted so declarations remain extensible.

use physis_core::{Dimension, Rational, parse_unit};
use physis_syntax::ast::{BinOp, Body, Expr, Member, UnaryOp};

use crate::check::world::{World, error};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// A known numeric body property with its unit and whether it must be a vector.
struct QuantityProperty {
    names: &'static [&'static str],
    unit: &'static str,
    vector: bool,
}

const QUANTITY_PROPERTIES: &[QuantityProperty] = &[
    QuantityProperty {
        names: &["gravity"],
        unit: "m/s^2",
        vector: true,
    },
    QuantityProperty {
        names: &["vel"],
        unit: "m/s",
        vector: true,
    },
    QuantityProperty {
        names: &["spacing", "size"],
        unit: "m",
        vector: false,
    },
    QuantityProperty {
        names: &["max_stretch"],
        unit: "1",
        vector: false,
    },
    QuantityProperty {
        names: &["yield_stress", "sigma_y", "hardening"],
        unit: "Pa",
        vector: false,
    },
    QuantityProperty {
        names: &["fracture_strength", "tensile_strength", "f_t"],
        unit: "Pa",
        vector: false,
    },
    QuantityProperty {
        names: &["fracture_energy", "G_c"],
        unit: "J/m^2",
        vector: false,
    },
    QuantityProperty {
        names: &["grip_velocity", "pull_velocity"],
        unit: "m/s",
        vector: false,
    },
    QuantityProperty {
        names: &["fracture_band", "crack_band", "band_width"],
        unit: "m",
        vector: false,
    },
];

/// Checks the known properties of a body declaration.
pub(crate) fn check_body_properties(world: &World, body: &Body) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    for member in &body.entries {
        let Member::Property(binding) = member else {
            continue;
        };
        let name = binding.name.as_str();
        match name {
            "omega" => check_angular_rate(body, "omega", &binding.value, &mut diagnostics),
            "fluid" => check_fluid(world, body, &binding.value, &mut diagnostics),
            "load_axis" => check_load_axis(body, &binding.value, &mut diagnostics),
            _ => {
                let Some(spec) = QUANTITY_PROPERTIES
                    .iter()
                    .find(|spec| spec.names.contains(&name))
                else {
                    continue;
                };
                let unit = parse_unit(spec.unit).expect("body property units are valid");
                let expected = *unit.dimension();
                if spec.vector {
                    check_vector(
                        body,
                        name,
                        &binding.value,
                        expected,
                        spec.unit,
                        &mut diagnostics,
                    );
                } else {
                    check_scalar(
                        body,
                        name,
                        &binding.value,
                        expected,
                        spec.unit,
                        &mut diagnostics,
                    );
                }
            }
        }
    }
    diagnostics
}

fn check_scalar(
    body: &Body,
    name: &str,
    value: &Expr,
    expected: Dimension,
    unit: &str,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match classify(value) {
        Ok(TypedValue::Scalar(found)) if found == expected => {}
        Ok(TypedValue::Scalar(found)) => diagnostics.push(property_error(
            body,
            name,
            format!("has dimension `{found}` but needs a `{unit}` quantity"),
        )),
        Ok(TypedValue::Vector(_)) => diagnostics.push(property_error(
            body,
            name,
            format!("must be a scalar `{unit}` quantity, not a vector"),
        )),
        Ok(TypedValue::Unknown) => {}
        Err(problem) => report_value_error(body, name, problem, diagnostics),
    }
}

fn check_vector(
    body: &Body,
    name: &str,
    value: &Expr,
    expected: Dimension,
    unit: &str,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match classify(value) {
        Ok(TypedValue::Vector(components)) => {
            for (index, found) in components.iter().enumerate() {
                if *found != expected {
                    diagnostics.push(property_error(
                        body,
                        name,
                        format!(
                            "component {} has dimension `{found}` but needs a `{unit}` quantity",
                            index + 1
                        ),
                    ));
                    return;
                }
            }
        }
        Ok(TypedValue::Scalar(_)) => diagnostics.push(property_error(
            body,
            name,
            format!("must be a vector `{unit}` quantity, e.g. `(0, 0)<{unit}>`"),
        )),
        Ok(TypedValue::Unknown) => {}
        Err(problem) => report_value_error(body, name, problem, diagnostics),
    }
}

/// Checks `omega`, which is a scalar angular speed in 2D and a vector angular
/// velocity in 3D. Both lower the same units (`1/s`), including `rad/s`.
fn check_angular_rate(
    body: &Body,
    name: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let expected = *parse_unit("1/s")
        .expect("the angular-rate unit is valid")
        .dimension();
    let components = match classify(value) {
        Ok(TypedValue::Scalar(found)) => vec![found],
        Ok(TypedValue::Vector(found)) => found,
        Ok(TypedValue::Unknown) => return,
        Err(problem) => {
            report_value_error(body, name, problem, diagnostics);
            return;
        }
    };
    for (index, found) in components.iter().enumerate() {
        if *found != expected {
            let detail = if components.len() == 1 {
                format!("has dimension `{found}` but needs an angular rate (`1/s`)")
            } else {
                format!(
                    "component {} has dimension `{found}` but needs an angular rate (`1/s`)",
                    index + 1
                )
            };
            diagnostics.push(property_error(body, name, detail));
            return;
        }
    }
}

fn check_fluid(world: &World, body: &Body, value: &Expr, diagnostics: &mut Vec<CheckDiagnostic>) {
    match value {
        Expr::Ident(name) | Expr::String(name) if world.materials.contains(name) => {}
        Expr::Ident(name) | Expr::String(name) => diagnostics.push(error(
            &body.name,
            DiagnosticKind::UndefinedReference { name: name.clone() },
            format!(
                "body `{}` names unknown material `{name}` in `fluid`",
                body.name
            ),
        )),
        _ => diagnostics.push(property_error(
            body,
            "fluid",
            "must name a declared material, as in `fluid: Water`",
        )),
    }
}

fn check_load_axis(body: &Body, value: &Expr, diagnostics: &mut Vec<CheckDiagnostic>) {
    match value {
        Expr::Ident(name) | Expr::String(name) if matches!(name.as_str(), "x" | "y" | "z") => {}
        _ => diagnostics.push(property_error(body, "load_axis", "must be `x`, `y` or `z`")),
    }
}

/// The shape and dimensions a body property value carries.
enum TypedValue {
    Scalar(Dimension),
    Vector(Vec<Dimension>),
    Unknown,
}

enum ValueError {
    Dimensional(String),
    Shape(String),
}

fn classify(expr: &Expr) -> Result<TypedValue, ValueError> {
    match expr {
        Expr::Quantity { value, unit } => {
            let Ok(phase) = parse_unit(&unit.text) else {
                // An unparseable unit is reported by the unit pass.
                return Ok(TypedValue::Unknown);
            };
            let dimension = *phase.dimension();
            match value.as_ref() {
                Expr::Tuple(items) => {
                    if items.iter().all(is_plain_number) {
                        Ok(TypedValue::Vector(vec![dimension; items.len()]))
                    } else {
                        Ok(TypedValue::Unknown)
                    }
                }
                Expr::Number(_) => Ok(TypedValue::Scalar(dimension)),
                other => scalar_dimension(other).map(|found| match found {
                    Some(dimension) => TypedValue::Scalar(dimension),
                    None => TypedValue::Unknown,
                }),
            }
        }
        Expr::Tuple(items) => {
            let mut dimensions = Vec::with_capacity(items.len());
            for item in items {
                match classify(item)? {
                    TypedValue::Scalar(dimension) => dimensions.push(dimension),
                    TypedValue::Vector(_) | TypedValue::Unknown => {
                        return Ok(TypedValue::Unknown);
                    }
                }
            }
            Ok(TypedValue::Vector(dimensions))
        }
        _ => scalar_dimension(expr).map(|found| match found {
            Some(dimension) => TypedValue::Scalar(dimension),
            None => TypedValue::Unknown,
        }),
    }
}

fn scalar_dimension(expr: &Expr) -> Result<Option<Dimension>, ValueError> {
    match expr {
        Expr::Number(_) => Ok(Some(Dimension::dimensionless())),
        Expr::Quantity { value, unit } => {
            if matches!(value.as_ref(), Expr::Tuple(_)) {
                return Err(ValueError::Shape(
                    "must be a scalar quantity, not a vector".to_string(),
                ));
            }
            let Ok(unit) = parse_unit(&unit.text) else {
                return Ok(None);
            };
            Ok(Some(*unit.dimension()))
        }
        Expr::Unary {
            op: UnaryOp::Neg | UnaryOp::Pos,
            expr,
        } => scalar_dimension(expr),
        Expr::Unary { .. } => Err(ValueError::Shape("must be a numeric scalar".to_string())),
        Expr::String(_) | Expr::InterpolatedString(_) => Err(ValueError::Shape(
            "must be a quantity, not a string".to_string(),
        )),
        Expr::Binary { op, lhs, rhs } => binary_dimension(*op, lhs, rhs),
        Expr::Ident(_) | Expr::Call { .. } | Expr::Member { .. } => Ok(None),
        _ => Ok(None),
    }
}

fn binary_dimension(op: BinOp, lhs: &Expr, rhs: &Expr) -> Result<Option<Dimension>, ValueError> {
    match op {
        BinOp::Add | BinOp::Sub => {
            let left = scalar_dimension(lhs)?;
            let right = scalar_dimension(rhs)?;
            match (left, right) {
                (Some(left), Some(right)) if left != right => Err(ValueError::Dimensional(
                    format!("cannot combine `{left}` and `{right}`"),
                )),
                (Some(dimension), _) | (None, Some(dimension)) => Ok(Some(dimension)),
                (None, None) => Ok(None),
            }
        }
        BinOp::Mul | BinOp::Div => {
            let Some(left) = scalar_dimension(lhs)? else {
                return Ok(None);
            };
            let Some(right) = scalar_dimension(rhs)? else {
                return Ok(None);
            };
            let value = if op == BinOp::Mul {
                left.mul(&right)
            } else {
                left.div(&right)
            };
            Ok(value)
        }
        BinOp::Pow => {
            let Some(left) = scalar_dimension(lhs)? else {
                return Ok(None);
            };
            let Some(exponent) = rational_exponent(rhs) else {
                return Ok(None);
            };
            Ok(left.pow(exponent))
        }
        BinOp::Range => Err(ValueError::Shape(
            "must be a scalar value, not a range".to_string(),
        )),
        _ => Ok(None),
    }
}

fn rational_exponent(expr: &Expr) -> Option<Rational> {
    match expr {
        Expr::Number(text) => text
            .parse::<i64>()
            .ok()
            .and_then(|value| Rational::new(value, 1)),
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
            Rational::new(numerator.parse().ok()?, denominator.parse().ok()?)
        }
        _ => None,
    }
}

fn is_plain_number(expr: &Expr) -> bool {
    match expr {
        Expr::Number(_) => true,
        Expr::Unary {
            op: UnaryOp::Neg | UnaryOp::Pos,
            expr,
        } => is_plain_number(expr),
        _ => false,
    }
}

fn report_value_error(
    body: &Body,
    name: &str,
    problem: ValueError,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match problem {
        ValueError::Dimensional(detail) => diagnostics.push(property_error(
            body,
            name,
            format!("is dimensionally invalid: {detail}"),
        )),
        ValueError::Shape(detail) => {
            diagnostics.push(property_error(body, name, detail));
        }
    }
}

fn property_error(body: &Body, property: &str, detail: impl Into<String>) -> CheckDiagnostic {
    let detail = detail.into();
    error(
        &body.name,
        DiagnosticKind::BodyProperty {
            property: property.to_string(),
            detail: detail.clone(),
        },
        format!("`{property}` {detail}"),
    )
}
