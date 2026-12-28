//! Lowering-time evaluation of material `constitutive` relations.
//!
//! The checker dimension-checks a constitutive relation against its target
//! binding. Lowering goes one step further: it substitutes the material's
//! scalar bindings so a constant relation becomes a number, and — where the
//! solver path carries a temperature field — evaluates a temperature-dependent
//! relation at the reference temperature. The run notes report the outcome and
//! what the solver does with the relation.

use std::collections::{BTreeMap, BTreeSet};

use physis_core::parse_unit;
use physis_syntax::ast::{BinOp, Binding, Constitutive, Expr, ExprKind, Material, UnaryOp};

/// The outcome of evaluating one `constitutive` relation at lowering time.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum ConstitutiveEvaluation {
    /// The relation depends only on scalar material bindings and evaluates to
    /// this SI value.
    Constant(f64),
    /// The relation is linear in the solver's temperature field: the SI value
    /// at the reference temperature and the slope per kelvin.
    Linear {
        /// Value at the reference temperature.
        at_reference: f64,
        /// Slope with respect to the temperature field.
        per_kelvin: f64,
    },
    /// The relation depends on the temperature field but is not linear. The
    /// SI value is evaluated at the reference temperature.
    TemperatureDependent {
        /// Value at the reference temperature.
        at_reference: f64,
    },
    /// The relation names identifiers that are neither scalar material
    /// bindings nor the solver's temperature field.
    Symbolic {
        /// The unresolved identifiers, sorted.
        names: Vec<String>,
    },
    /// The relation uses a construct the scalar evaluator does not evaluate.
    Unsupported,
}

/// Evaluates every `constitutive` relation on a material's flat bindings.
///
/// `temperature_field` names the field the solver carries for the material and
/// `reference_temperature` is the temperature (in K) a T-dependent relation is
/// evaluated at, when the path has one.
pub(crate) fn evaluate_material(
    material: &Material,
    temperature_field: Option<&str>,
    reference_temperature: Option<f64>,
) -> Vec<(String, ConstitutiveEvaluation)> {
    let bindings = scalar_bindings(&material.entries);
    material
        .constitutive
        .iter()
        .map(|equation| {
            (
                equation.target.clone(),
                evaluate_equation(
                    equation,
                    &bindings,
                    temperature_field,
                    reference_temperature,
                ),
            )
        })
        .collect()
}

/// The scalar material bindings that lower to an SI value. Bindings that
/// cannot be evaluated from constants alone are skipped.
fn scalar_bindings(entries: &[Binding]) -> BTreeMap<String, f64> {
    let mut values = BTreeMap::new();
    let mut pending: Vec<&Binding> = entries.iter().collect();
    loop {
        let mut progressed = false;
        let mut unresolved = Vec::new();
        for binding in pending {
            let mut unknown = BTreeSet::new();
            match eval_scalar(&binding.value, &values, None, &mut unknown) {
                Some(value) if unknown.is_empty() => {
                    values.insert(binding.name.clone(), value);
                    progressed = true;
                }
                _ => unresolved.push(binding),
            }
        }
        pending = unresolved;
        if !progressed {
            break;
        }
    }
    values
}

fn evaluate_equation(
    equation: &Constitutive,
    bindings: &BTreeMap<String, f64>,
    temperature_field: Option<&str>,
    reference_temperature: Option<f64>,
) -> ConstitutiveEvaluation {
    let mut unknown = BTreeSet::new();
    let value = eval_scalar(&equation.value, bindings, None, &mut unknown);
    if unknown.is_empty() {
        return match value {
            Some(value) => ConstitutiveEvaluation::Constant(value),
            None => ConstitutiveEvaluation::Unsupported,
        };
    }
    let names: Vec<String> = unknown.into_iter().collect();
    let (Some(field), Some(reference)) = (temperature_field, reference_temperature) else {
        return ConstitutiveEvaluation::Symbolic { names };
    };
    if names.iter().any(|name| name != field) {
        return ConstitutiveEvaluation::Symbolic { names };
    }
    let evaluated = |temperature: f64| {
        let mut unresolved = BTreeSet::new();
        let value = eval_scalar(
            &equation.value,
            bindings,
            Some((field, temperature)),
            &mut unresolved,
        );
        value.filter(|_| unresolved.is_empty())
    };
    let Some(at_reference) = evaluated(reference) else {
        return ConstitutiveEvaluation::Unsupported;
    };
    if !at_reference.is_finite() {
        return ConstitutiveEvaluation::Unsupported;
    }
    if reference < 1.0 {
        return ConstitutiveEvaluation::TemperatureDependent { at_reference };
    }
    let (Some(forward), Some(backward)) = (evaluated(reference + 1.0), evaluated(reference - 1.0))
    else {
        return ConstitutiveEvaluation::TemperatureDependent { at_reference };
    };
    if !(forward.is_finite() && backward.is_finite()) {
        return ConstitutiveEvaluation::TemperatureDependent { at_reference };
    }
    let forward = forward - at_reference;
    let backward = at_reference - backward;
    if !(forward.is_finite() && backward.is_finite()) {
        return ConstitutiveEvaluation::TemperatureDependent { at_reference };
    }
    let scale = forward
        .abs()
        .max(backward.abs())
        .max(at_reference.abs())
        .max(1.0);
    if (forward - backward).abs() > 1e-9 * scale {
        return ConstitutiveEvaluation::TemperatureDependent { at_reference };
    }
    let per_kelvin = 0.5 * (forward + backward);
    if per_kelvin.abs() <= 1e-12 * at_reference.abs().max(1.0) {
        ConstitutiveEvaluation::Constant(at_reference)
    } else {
        ConstitutiveEvaluation::Linear {
            at_reference,
            per_kelvin,
        }
    }
}

/// Evaluates a scalar expression in SI units, recording identifiers that are
/// not material bindings or the optional temperature field.
fn eval_scalar(
    expr: &Expr,
    bindings: &BTreeMap<String, f64>,
    temperature: Option<(&str, f64)>,
    unknown: &mut BTreeSet<String>,
) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        ExprKind::Quantity { value, unit } => {
            let value = eval_scalar(value, bindings, temperature, unknown)?;
            let unit = parse_unit(&unit.text).ok()?;
            Some(value * unit.scale())
        }
        ExprKind::Ident(name) => {
            if let Some(value) = bindings.get(name) {
                return Some(*value);
            }
            if let Some((field, value)) = temperature
                && name == field
            {
                return Some(value);
            }
            unknown.insert(name.clone());
            None
        }
        ExprKind::Unary { op, expr } => match op {
            UnaryOp::Neg => Some(-eval_scalar(expr, bindings, temperature, unknown)?),
            UnaryOp::Pos => eval_scalar(expr, bindings, temperature, unknown),
            UnaryOp::Not => None,
        },
        ExprKind::Binary { op, lhs, rhs } => {
            let lhs = eval_scalar(lhs, bindings, temperature, unknown);
            let rhs = eval_scalar(rhs, bindings, temperature, unknown);
            let (Some(lhs), Some(rhs)) = (lhs, rhs) else {
                return None;
            };
            match op {
                BinOp::Add => Some(lhs + rhs),
                BinOp::Sub => Some(lhs - rhs),
                BinOp::Mul => Some(lhs * rhs),
                BinOp::Div => Some(lhs / rhs),
                BinOp::Pow => Some(lhs.powf(rhs)),
                _ => None,
            }
        }
        ExprKind::Abs(inner) => Some(eval_scalar(inner, bindings, temperature, unknown)?.abs()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{ConstitutiveEvaluation, evaluate_material};
    use physis_syntax::ast::{Item, Material};
    use physis_syntax::parse;

    fn lower_source(source: &str) -> (Material, Vec<(String, ConstitutiveEvaluation)>) {
        let items = parse(source).expect("the test module parses");
        let material = items
            .into_iter()
            .find_map(|item| match item {
                Item::Material(material) => Some(material),
                _ => None,
            })
            .expect("the test module declares a material");
        let evaluated = evaluate_material(&material, Some("T"), Some(293.15));
        (material, evaluated)
    }

    fn lower_source_at(
        source: &str,
        reference: f64,
    ) -> (Material, Vec<(String, ConstitutiveEvaluation)>) {
        let (material, _) = lower_source(source);
        let evaluated = evaluate_material(&material, Some("T"), Some(reference));
        (material, evaluated)
    }

    #[test]
    fn a_constant_relation_evaluates_with_its_units() {
        let (material, evaluated) = lower_source(
            r#"
material Steel {
    rho: 7850.0<kg/m³>,
    rho0: 7.85<g/cm³>,
    constitutive rho = rho0
}
"#,
        );
        assert_eq!(material.name, "Steel");
        match &evaluated[0].1 {
            ConstitutiveEvaluation::Constant(value) => {
                assert!((value - 7850.0).abs() < 1e-9, "{value}");
            }
            other => panic!("expected a constant relation, got {other:?}"),
        }
    }

    #[test]
    fn a_temperature_linear_relation_evaluates_at_reference_and_slope() {
        let (_, evaluated) = lower_source(
            r#"
material Steel {
    k: 45.0<W/(m*K)>, k0: 45.0<W/(m*K)>, T_ref: 293.15<K>,
    constitutive k = k0 * (1.0 - 0.001<1/K> * (T - T_ref))
}
"#,
        );
        match &evaluated[0].1 {
            ConstitutiveEvaluation::Linear {
                at_reference,
                per_kelvin,
            } => {
                assert!((at_reference - 45.0).abs() < 1e-12, "{at_reference}");
                assert!((per_kelvin + 0.045).abs() < 1e-12, "{per_kelvin}");
            }
            other => panic!("expected a linear relation, got {other:?}"),
        }
    }

    #[test]
    fn a_density_relation_warm_by_one_kelvin_drops_by_rho0_beta() {
        let (_, evaluated) = lower_source(
            r#"
material Water {
    rho0: 998.0<kg/m³>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>,
    constitutive rho = rho0 * (1.0 - beta * (T - T_ref))
}
"#,
        );
        match &evaluated[0].1 {
            ConstitutiveEvaluation::Linear {
                at_reference,
                per_kelvin,
            } => {
                assert!((at_reference - 998.0).abs() < 1e-12, "{at_reference}");
                let expected = -998.0 * 2.1e-4;
                assert!((per_kelvin - expected).abs() < 1e-12, "{per_kelvin}");
            }
            other => panic!("expected a linear relation, got {other:?}"),
        }
    }

    #[test]
    fn a_nonlinear_temperature_relation_only_reports_the_reference_value() {
        let (_, evaluated) = lower_source(
            r#"
material Water {
    rho0: 998.0<kg/m³>, beta: 2.1e-4<1/K>, T_ref: 293.15<K>,
    constitutive rho = rho0 * (1.0 - beta * (T - T_ref) * (T - T_ref))
}
"#,
        );
        match &evaluated[0].1 {
            ConstitutiveEvaluation::TemperatureDependent { at_reference } => {
                assert!((at_reference - 998.0).abs() < 1e-12, "{at_reference}");
            }
            other => panic!("expected a non-linear relation, got {other:?}"),
        }
    }

    #[test]
    fn a_relation_over_other_symbols_stays_symbolic() {
        let (_, evaluated) = lower_source(
            r#"
material Steel {
    k0: 45.0<W/(m*K)>,
    constitutive k = k0 * (p / p_ref)
}
"#,
        );
        assert_eq!(
            evaluated,
            vec![(
                "k".to_string(),
                ConstitutiveEvaluation::Symbolic {
                    names: vec!["p".to_string(), "p_ref".to_string()]
                }
            )]
        );
    }

    #[test]
    fn a_relation_that_uses_a_gradient_is_unsupported() {
        let (_, evaluated) = lower_source(
            r#"
material Steel {
    k0: 45.0<W/(m*K)>,
    constitutive k = k0 + |∇T|
}
"#,
        );
        assert_eq!(
            evaluated,
            vec![("k".to_string(), ConstitutiveEvaluation::Unsupported)]
        );
    }

    #[test]
    fn sub_kelvin_reference_and_non_finite_probes_stay_safe() {
        let (_, sub_kelvin) = lower_source_at(
            r#"
material Helium {
    k: 1.0<W/(m*K)>, k0: 1.0<W/(m*K)>, T_ref: 0.5<K>,
    constitutive k = k0 * (T / 1.0<K>)
}
"#,
            0.5,
        );
        assert_eq!(
            sub_kelvin,
            vec![(
                "k".to_string(),
                ConstitutiveEvaluation::TemperatureDependent { at_reference: 0.5 }
            )]
        );

        let (_, pole_backward) = lower_source_at(
            r#"
material Singular {
    k: 1.0<W/(m*K)>, k0: 1.0<W/(m*K)>, T_ref: 2.0<K>,
    constitutive k = k0 * (1.0<K> / (T - 1.0<K>))
}
"#,
            2.0,
        );
        assert_eq!(
            pole_backward,
            vec![(
                "k".to_string(),
                ConstitutiveEvaluation::TemperatureDependent { at_reference: 1.0 }
            )]
        );

        let (_, pole_at_ref) = lower_source_at(
            r#"
material Singular {
    k: 1.0<W/(m*K)>, k0: 1.0<W/(m*K)>, T_ref: 2.0<K>,
    constitutive k = k0 * (1.0<K> / (T - 2.0<K>))
}
"#,
            2.0,
        );
        assert_eq!(
            pole_at_ref,
            vec![("k".to_string(), ConstitutiveEvaluation::Unsupported)]
        );
    }
}
