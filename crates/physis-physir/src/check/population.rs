//! Checks for `population` declarations.
//!
//! A population names a declared species, an initial molecule count and at
//! least one positive per-capita rate. The optional `over` domain must be a
//! declared domain, and optional `replicates` and `seed` properties must be
//! non-negative integers.

use physis_core::parse_unit;
use physis_syntax::Span;
use physis_syntax::ast::{Expr, ExprKind, Member, Population};

use crate::check::bindings::{is_text_expr, is_text_property};
use crate::check::world::{World, error};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Rate dimension of a per-capita birth or death rate, in `1/s`.
const RATE_UNIT: &str = "1/s";

/// Checks a population's species, domain, count, rates and optional controls.
pub(crate) fn check_population(world: &World, population: &Population) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();

    check_species(world, population, &mut diagnostics);
    for member in &population.entries {
        if let Member::Property(binding) = member
            && is_text_property(&binding.name)
            && !is_text_expr(&binding.value)
        {
            diagnostics.push(property_error_at(
                population,
                &binding.name,
                binding.value.span,
                "must be a string or name",
            ));
        }
    }
    if let Some(domain) = &population.over
        && !world.domains.contains(domain)
    {
        diagnostics.push(error(
            &population.name,
            DiagnosticKind::UndefinedReference {
                name: domain.clone(),
            },
            format!(
                "population `{}` is declared over unknown domain `{domain}`",
                population.name
            ),
        ));
    }

    match property(population, "count") {
        Some(expr) => match integer_value(expr) {
            Some(count) if count > 0 => {}
            Some(_) => diagnostics.push(property_error_at(
                population,
                "count",
                expr.span,
                "must be a positive integer, e.g. `count: 100`",
            )),
            None => diagnostics.push(property_error_at(
                population,
                "count",
                expr.span,
                "must be an integer literal, e.g. `count: 100`",
            )),
        },
        None => diagnostics.push(property_error(
            population,
            "count",
            "is required, e.g. `count: 100`",
        )),
    }

    let mut has_rate = false;
    for name in ["birth", "death"] {
        let Some(expr) = property(population, name) else {
            continue;
        };
        has_rate = true;
        match rate_value(expr) {
            Some(value) if value > 0.0 => {}
            Some(_) => diagnostics.push(property_error_at(
                population,
                name,
                expr.span,
                "must be a positive rate, e.g. `0.5<1/s>`",
            )),
            None => diagnostics.push(property_error_at(
                population,
                name,
                expr.span,
                "must be a `1/s` quantity, e.g. `0.5<1/s>`",
            )),
        }
    }
    if !has_rate {
        diagnostics.push(property_error(
            population,
            "birth",
            "a population needs a positive `birth` and/or `death` rate",
        ));
    }

    for name in ["replicates", "seed"] {
        let Some(expr) = property(population, name) else {
            continue;
        };
        let minimum = if name == "replicates" { 1 } else { 0 };
        match integer_value(expr) {
            Some(value) if value >= minimum => {}
            _ => diagnostics.push(property_error_at(
                population,
                name,
                expr.span,
                format!("must be an integer of at least {minimum}"),
            )),
        }
    }

    diagnostics
}

fn check_species(world: &World, population: &Population, diagnostics: &mut Vec<CheckDiagnostic>) {
    let named = match property(population, "species") {
        Some(expr) => match &expr.kind {
            ExprKind::Ident(name) | ExprKind::String(name) => Some(name.clone()),
            _ => {
                let mut diagnostic = error(
                    &population.name,
                    DiagnosticKind::PopulationSpecies { name: None },
                    format!(
                        "population `{}` has a `species` binding that must be a species name",
                        population.name
                    ),
                );
                diagnostic.fill_span(expr.span);
                diagnostics.push(diagnostic);
                None
            }
        },
        None => population.ty.arg.clone(),
    };
    match named {
        Some(name) if world.declares_species(&name) => {}
        Some(name) => diagnostics.push(error(
            &population.name,
            DiagnosticKind::PopulationSpecies {
                name: Some(name.clone()),
            },
            format!(
                "population `{}` names undeclared species `{name}`",
                population.name
            ),
        )),
        None => diagnostics.push(error(
            &population.name,
            DiagnosticKind::PopulationSpecies { name: None },
            format!(
                "population `{}` must name a declared species, e.g. `species: Bacterium`",
                population.name
            ),
        )),
    }
}

fn property<'a>(population: &'a Population, name: &str) -> Option<&'a Expr> {
    population.entries.iter().find_map(|member| match member {
        Member::Property(binding) if binding.name == name => Some(&binding.value),
        _ => None,
    })
}

fn property_error(
    population: &Population,
    property: &str,
    detail: impl Into<String>,
) -> CheckDiagnostic {
    property_error_at(population, property, Span::new(0, 0), detail)
}

fn property_error_at(
    population: &Population,
    property: &str,
    span: Span,
    detail: impl Into<String>,
) -> CheckDiagnostic {
    let detail = detail.into();
    let mut diagnostic = error(
        &population.name,
        DiagnosticKind::PopulationProperty {
            property: property.to_string(),
            detail: detail.clone(),
        },
        format!("`{property}` {detail}"),
    );
    diagnostic.fill_span(span);
    diagnostic
}

fn integer_value(expr: &Expr) -> Option<u64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        _ => None,
    }
}

fn rate_value(expr: &Expr) -> Option<f64> {
    let ExprKind::Quantity { value, unit } = &expr.kind else {
        return None;
    };
    let magnitude = match &value.kind {
        ExprKind::Number(text) => text.parse::<f64>().ok()?,
        _ => return None,
    };
    let parsed = parse_unit(&unit.text).ok()?;
    let rate = parse_unit(RATE_UNIT).expect("the rate unit is valid");
    (parsed.dimension() == rate.dimension()).then_some(magnitude)
}
