//! Typed checks for declaration attributes and material/species bindings.
//!
//! Domain attributes that carry a known meaning have a fixed shape and
//! dimension: `adaptive` is a positive, increasing range of lengths and
//! `inflow` is a positive velocity (`box` is owned by
//! [`super::geometry`]). Known material, species and reaction bindings
//! similarly carry a dimension, a string-like label or a reference, and a
//! reaction's `rate` is a typed rate law, so a value written with the wrong
//! unit, kind or target is diagnosed here rather than being carried into
//! lowering. Unknown attribute and binding names stay uninterpreted so the
//! language keeps its extensible declaration form.

use std::collections::BTreeMap;

use physis_core::{Base, Dimension, Rational, parse_unit};
use physis_syntax::Span;
use physis_syntax::ast::{
    Argument, BinOp, Binding, Constitutive, Domain, Expr, ExprKind, Material, Reaction, Species,
    UnaryOp,
};

use crate::calculus::rational_exponent;
use crate::check::world::{World, dimensionless_integer, error};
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
        name: "youngs",
        unit: "Pa",
    },
    TypedName {
        name: "nu",
        unit: "1",
    },
    TypedName {
        name: "poisson",
        unit: "1",
    },
    TypedName {
        name: "viscosity",
        unit: "Pa*s",
    },
    TypedName {
        name: "dynamic_viscosity",
        unit: "Pa*s",
    },
    TypedName {
        name: "D",
        unit: "m^2/s",
    },
    TypedName {
        name: "diffusivity",
        unit: "m^2/s",
    },
];

const SPECIES_BINDINGS: &[TypedName] = &[
    TypedName {
        name: "D",
        unit: "m^2/s",
    },
    TypedName {
        name: "diffusivity",
        unit: "m^2/s",
    },
    TypedName {
        name: "charge",
        unit: "1",
    },
];

const REACTION_BINDINGS: &[TypedName] = &[TypedName {
    name: "activation_energy",
    unit: "J/mol",
}];

/// Binding and property names that carry human-readable text or a name rather
/// than a physical quantity.
const TEXT_PROPERTIES: &[&str] = &["title", "label", "name", "description", "units", "formula"];

/// Whether `name` is a known text-valued binding or property.
pub(crate) fn is_text_property(name: &str) -> bool {
    TEXT_PROPERTIES.contains(&name)
}

/// Whether `expr` can supply text. Chemical formulas and other name-like
/// bindings may be written as a bare identifier (`formula: O2`) as well as a
/// quoted string.
pub(crate) fn is_text_expr(expr: &Expr) -> bool {
    matches!(
        expr.kind,
        ExprKind::String(_) | ExprKind::InterpolatedString(_) | ExprKind::Ident(_)
    )
}

/// Checks a known text-valued binding in a declaration entry list.
fn check_text_bindings_in(
    declaration: &str,
    phase: Option<&str>,
    bindings: &[Binding],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let context = phase
        .map(|phase| format!(" in phase `{phase}`"))
        .unwrap_or_default();
    for binding in bindings {
        if !is_text_property(&binding.name) || is_text_expr(&binding.value) {
            continue;
        }
        let mut diagnostic = error(
            declaration,
            DiagnosticKind::BindingType {
                binding: binding.name.clone(),
                expected: "text".to_string(),
            },
            format!(
                "binding `{}`{context} must be a string or name, e.g. `{}: \"…\"`",
                binding.name, binding.name
            ),
        );
        diagnostic.fill_span(binding.value.span);
        diagnostics.push(diagnostic);
    }
}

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
    let mut has_boundary = false;
    for attribute in &domain.attributes {
        match attribute.name.as_str() {
            "adaptive" => check_adaptive(domain, &attribute.value, &mut diagnostics),
            "inflow" => check_inflow(domain, &attribute.value, &mut diagnostics),
            "boundary" => {
                let problem = if has_boundary {
                    Some("can only be set once")
                } else if matches!(&attribute.value.kind, ExprKind::Ident(mode)
                    if matches!(mode.as_str(), "periodic" | "no_flux" | "free_slip" | "no_slip"))
                {
                    None
                } else {
                    Some(
                        "must be `periodic` or `no_flux`, or `free_slip` or `no_slip` around a `SoftBody`",
                    )
                };
                has_boundary = true;
                if let Some(problem) = problem {
                    let mut diagnostic = attribute_error(domain, "boundary", problem);
                    diagnostic.fill_span(attribute.value.span);
                    diagnostics.push(diagnostic);
                }
            }
            name if is_text_property(name) && !is_text_expr(&attribute.value) => {
                let mut diagnostic = attribute_error(
                    domain,
                    name,
                    "must be a string or name, e.g. `title: \"…\"`",
                );
                diagnostic.fill_span(attribute.value.span);
                diagnostics.push(diagnostic);
            }
            _ => {}
        }
    }
    diagnostics
}

/// A physical range a material or species binding must lie in.
#[derive(Debug, Clone, Copy)]
enum PropertyLimit {
    /// Strictly positive (densities, heat capacities, reference temperatures,
    /// elastic moduli).
    Positive,
    /// Non-negative (conductivities, viscosities, diffusivities).
    NonNegative,
    /// An isotropic Poisson ratio, strictly between `-1` and `0.5`.
    Poisson,
}

impl PropertyLimit {
    fn check(self, value: f64) -> Result<(), String> {
        if !value.is_finite() {
            return Err("must be finite".to_string());
        }
        match self {
            PropertyLimit::Positive if value > 0.0 => Ok(()),
            PropertyLimit::Positive => Err(format!("must be positive, found `{value}`")),
            PropertyLimit::NonNegative if value >= 0.0 => Ok(()),
            PropertyLimit::NonNegative => Err(format!("must be non-negative, found `{value}`")),
            PropertyLimit::Poisson if value > -1.0 && value < 0.5 => Ok(()),
            PropertyLimit::Poisson => Err(format!(
                "must lie strictly between -1 and 0.5, found `{value}`"
            )),
        }
    }
}

/// The physical admissibility rule for a known material binding.
fn material_property_limit(name: &str) -> Option<PropertyLimit> {
    Some(match name {
        "rho" | "rho0" | "cp" | "T_ref" | "E" | "youngs" => PropertyLimit::Positive,
        "k" | "mu" | "viscosity" | "dynamic_viscosity" | "D" | "diffusivity" => {
            PropertyLimit::NonNegative
        }
        "nu" | "poisson" => PropertyLimit::Poisson,
        _ => return None,
    })
}

/// Checks that the known bindings of a material match their dimensions and
/// are physically admissible.
pub(crate) fn check_material(world: &World, material: &Material) -> Vec<CheckDiagnostic> {
    let material_env = binding_environment(world, MATERIAL_BINDINGS, &material.entries);
    let mut diagnostics = check_bindings_in(
        &material.name,
        None,
        &material.entries,
        MATERIAL_BINDINGS,
        &material_env,
    );
    check_text_bindings_in(&material.name, None, &material.entries, &mut diagnostics);
    let material_constants = constant_bindings(BTreeMap::new(), &material.entries);
    check_material_limits(
        &material.name,
        None,
        &material.entries,
        &material_constants,
        &mut diagnostics,
    );
    let material_targets = binding_names(&material.entries);
    diagnostics.extend(check_constitutive(
        &material.name,
        None,
        &material_targets,
        &material_env,
        &material.constitutive,
        &material_constants,
    ));
    let mut seen = std::collections::BTreeSet::new();
    for phase in &material.phases {
        if !seen.insert(phase.name.as_str()) {
            diagnostics.push(error(
                &material.name,
                DiagnosticKind::DuplicatePhase {
                    phase: phase.name.clone(),
                },
                format!(
                    "phase `{}` is declared more than once in material `{}`",
                    phase.name, material.name
                ),
            ));
        }
        let mut phase_env = material_env.clone();
        resolve_binding_dimensions(&phase.entries, &mut phase_env);
        diagnostics.extend(check_bindings_in(
            &material.name,
            Some(&phase.name),
            &phase.entries,
            MATERIAL_BINDINGS,
            &phase_env,
        ));
        check_text_bindings_in(
            &material.name,
            Some(&phase.name),
            &phase.entries,
            &mut diagnostics,
        );
        let phase_constants = constant_bindings(material_constants.clone(), &phase.entries);
        check_material_limits(
            &material.name,
            Some(&phase.name),
            &phase.entries,
            &phase_constants,
            &mut diagnostics,
        );
        let mut phase_targets = material_targets.clone();
        phase_targets.extend(binding_names(&phase.entries));
        diagnostics.extend(check_constitutive(
            &material.name,
            Some(&phase.name),
            &phase_targets,
            &phase_env,
            &phase.constitutive,
            &phase_constants,
        ));
    }
    diagnostics
}

/// The declared binding names in an entry list.
fn binding_names(entries: &[Binding]) -> std::collections::BTreeSet<String> {
    entries.iter().map(|binding| binding.name.clone()).collect()
}

/// Dimensions seeded by the module's declared fields, with the solver's
/// temperature field `T` typed as kelvin unless a field declaration overrides
/// it. Constitutive and material expressions see these symbols.
fn field_seed_dimensions(world: &World) -> BTreeMap<String, Dimension> {
    let mut dimensions = BTreeMap::new();
    if let Ok(temperature) = parse_unit("K") {
        dimensions.insert("T".to_string(), *temperature.dimension());
    }
    for (name, dimension) in world.field_dimensions() {
        dimensions.insert(name.clone(), dimension);
    }
    dimensions
}

fn known_dimensions(known: &[TypedName]) -> BTreeMap<String, Dimension> {
    known
        .iter()
        .filter_map(|spec| {
            let unit = parse_unit(spec.unit).ok()?;
            Some((spec.name.to_string(), *unit.dimension()))
        })
        .collect()
}

/// The dimension environment for a set of bindings: declared fields and `T`,
/// the known binding dimensions, and every binding whose expression can be
/// typed from those.
fn binding_environment(
    world: &World,
    known: &[TypedName],
    entries: &[Binding],
) -> BTreeMap<String, Dimension> {
    let mut dimensions = field_seed_dimensions(world);
    dimensions.extend(known_dimensions(known));
    resolve_binding_dimensions(entries, &mut dimensions);
    dimensions
}

/// Resolves the declared bindings' own dimensions by fixed point, so a
/// constitutive target declared through an expression can still be typed.
fn resolve_binding_dimensions(entries: &[Binding], dimensions: &mut BTreeMap<String, Dimension>) {
    let mut rounds = entries.len().saturating_mul(2).saturating_add(4);
    loop {
        if rounds == 0 {
            break;
        }
        rounds -= 1;
        let mut progressed = false;
        for binding in entries {
            let mut attempt = dimensions.clone();
            attempt.remove(&binding.name);
            if let Ok(Some(dimension)) = expression_dimension_with(&binding.value, &attempt)
                && dimensions.get(&binding.name) != Some(&dimension)
            {
                dimensions.insert(binding.name.clone(), dimension);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
}

/// The constant scalar values of a binding list, resolved by fixed point in
/// SI units. Bindings that depend on fields or unknown names are skipped.
fn constant_bindings(
    mut values: BTreeMap<String, f64>,
    entries: &[Binding],
) -> BTreeMap<String, f64> {
    let mut rounds = entries.len().saturating_mul(2).saturating_add(4);
    loop {
        if rounds == 0 {
            break;
        }
        rounds -= 1;
        let mut progressed = false;
        for binding in entries {
            let mut others = values.clone();
            others.remove(&binding.name);
            if let Some(value) = evaluate_constant(&binding.value, &others)
                && values.get(&binding.name) != Some(&value)
            {
                values.insert(binding.name.clone(), value);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    values
}

/// Evaluates a constant scalar expression in SI units.
fn evaluate_constant(expr: &Expr, values: &BTreeMap<String, f64>) -> Option<f64> {
    match &expr.kind {
        ExprKind::Number(text) => text.parse().ok(),
        ExprKind::Quantity { value, unit } => {
            let unit = parse_unit(&unit.text).ok()?;
            Some(evaluate_constant(value, values)? * unit.scale())
        }
        ExprKind::Ident(name) => values.get(name).copied(),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => Some(-evaluate_constant(expr, values)?),
        ExprKind::Unary {
            op: UnaryOp::Pos,
            expr,
        } => evaluate_constant(expr, values),
        ExprKind::Binary { op, lhs, rhs } => {
            let left = evaluate_constant(lhs, values)?;
            let right = evaluate_constant(rhs, values)?;
            match op {
                BinOp::Add => Some(left + right),
                BinOp::Sub => Some(left - right),
                BinOp::Mul => Some(left * right),
                BinOp::Div if right != 0.0 => Some(left / right),
                BinOp::Pow if right.is_finite() && right.fract() == 0.0 => {
                    if !(-i32::MAX as f64..=i32::MAX as f64).contains(&right) {
                        return None;
                    }
                    Some(left.powi(right as i32))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Reports constant material bindings that violate their physical range.
fn check_material_limits(
    declaration: &str,
    phase: Option<&str>,
    entries: &[Binding],
    constants: &BTreeMap<String, f64>,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let context = phase
        .map(|phase| format!(" in phase `{phase}`"))
        .unwrap_or_default();
    for binding in entries {
        let Some(limit) = material_property_limit(&binding.name) else {
            continue;
        };
        let mut others = constants.clone();
        others.remove(&binding.name);
        let Some(value) = evaluate_constant(&binding.value, &others) else {
            continue;
        };
        if let Err(detail) = limit.check(value) {
            let mut diagnostic = error(
                declaration,
                DiagnosticKind::MaterialProperty {
                    binding: binding.name.clone(),
                    detail: detail.clone(),
                },
                format!("binding `{}`{context} {detail}", binding.name),
            );
            diagnostic.fill_span(binding.value.span);
            diagnostics.push(diagnostic);
        }
    }
}

/// Checks each constitutive equation's target and right-hand side against the
/// target binding's dimension. A target with no known dimension, or a
/// right-hand side that depends on untyped names, is left uninterpreted.
fn check_constitutive(
    declaration: &str,
    phase: Option<&str>,
    targets: &std::collections::BTreeSet<String>,
    dimensions: &BTreeMap<String, Dimension>,
    equations: &[Constitutive],
    constants: &BTreeMap<String, f64>,
) -> Vec<CheckDiagnostic> {
    let context = phase
        .map(|phase| format!(" in phase `{phase}`"))
        .unwrap_or_default();
    let mut diagnostics = Vec::new();
    for equation in equations {
        if !targets.contains(&equation.target) {
            diagnostics.push(error(
                declaration,
                DiagnosticKind::UndefinedReference {
                    name: equation.target.clone(),
                },
                format!(
                    "constitutive equation targets undeclared binding `{}`{context}",
                    equation.target
                ),
            ));
            continue;
        }
        let Some(expected) = dimensions.get(&equation.target).copied() else {
            continue;
        };
        match expression_dimension_with(&equation.value, dimensions) {
            Ok(Some(found)) if found != expected => diagnostics.push(error(
                declaration,
                DiagnosticKind::ConstitutiveDimension {
                    target: equation.target.clone(),
                    expected,
                    found,
                },
                format!(
                    "constitutive equation for `{}`{context} has dimension `{found}` but its target requires `{expected}`",
                    equation.target
                ),
            )),
            Ok(_) => {}
            Err(problem) => report_value_error(
                declaration,
                &format!("constitutive equation for `{}`{context}", equation.target),
                problem,
                &mut diagnostics,
            ),
        }
        if let Some(limit) = material_property_limit(&equation.target) {
            let mut others = constants.clone();
            others.remove(&equation.target);
            if let Some(value) = evaluate_constant(&equation.value, &others)
                && let Err(detail) = limit.check(value)
            {
                let mut diagnostic = error(
                    declaration,
                    DiagnosticKind::MaterialProperty {
                        binding: equation.target.clone(),
                        detail: detail.clone(),
                    },
                    format!(
                        "constitutive relation for `{}`{context} {detail}",
                        equation.target
                    ),
                );
                diagnostic.fill_span(equation.value.span);
                diagnostics.push(diagnostic);
            }
        }
    }
    diagnostics
}

/// Checks that the known bindings of a species declaration match their
/// dimensions, and that a species relation names a declared domain.
pub(crate) fn check_species(world: &World, species: &Species) -> Vec<CheckDiagnostic> {
    let env = binding_environment(world, SPECIES_BINDINGS, &species.entries);
    let mut diagnostics = check_bindings_in(
        &species.name,
        None,
        &species.entries,
        SPECIES_BINDINGS,
        &env,
    );
    check_text_bindings_in(&species.name, None, &species.entries, &mut diagnostics);
    let constants = constant_bindings(BTreeMap::new(), &species.entries);
    for binding in &species.entries {
        if binding.name == "atoms" {
            diagnose_species_property(
                &species.name,
                "atoms",
                "is not supported; declare a `formula` so atom counts come from the formula",
                binding.value.span,
                &mut diagnostics,
            );
            continue;
        }
        if binding.name == "charge"
            && matches!(
                expression_dimension_with(&binding.value, &env),
                Ok(Some(dimension)) if dimension.is_dimensionless()
            )
            && let Err(detail) = dimensionless_integer(&binding.value)
        {
            diagnose_species_property(
                &species.name,
                "charge",
                &detail,
                binding.value.span,
                &mut diagnostics,
            );
        }
        if matches!(binding.name.as_str(), "D" | "diffusivity") {
            let mut others = constants.clone();
            others.remove(&binding.name);
            if let Some(value) = evaluate_constant(&binding.value, &others)
                && let Err(detail) = PropertyLimit::NonNegative.check(value)
            {
                diagnose_species_property(
                    &species.name,
                    &binding.name,
                    &detail,
                    binding.value.span,
                    &mut diagnostics,
                );
            }
        }
    }
    if let Some(domain) = &species.domain
        && !world.domains.contains(domain)
    {
        diagnostics.push(error(
            &species.name,
            DiagnosticKind::UndefinedReference {
                name: domain.clone(),
            },
            format!("species `{}` names unknown domain `{domain}`", species.name),
        ));
    }
    diagnostics
}

fn diagnose_species_property(
    declaration: &str,
    binding: &str,
    detail: &str,
    span: Span,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let mut diagnostic = error(
        declaration,
        DiagnosticKind::SpeciesProperty {
            binding: binding.to_string(),
            detail: detail.to_string(),
        },
        format!("binding `{binding}` {detail}"),
    );
    diagnostic.fill_span(span);
    diagnostics.push(diagnostic);
}

/// Checks that the known bindings of a reaction declaration match their
/// dimensions and that any `rate` binding is a typed rate law.
pub(crate) fn check_reaction(world: &World, reaction: &Reaction) -> Vec<CheckDiagnostic> {
    let dimensions = binding_environment(world, REACTION_BINDINGS, &reaction.entries);
    let mut diagnostics = check_bindings_in(
        &reaction.name,
        None,
        &reaction.entries,
        REACTION_BINDINGS,
        &dimensions,
    );
    check_text_bindings_in(&reaction.name, None, &reaction.entries, &mut diagnostics);
    if let Some(over) = &reaction.over {
        crate::check::balance::check_domain_set(world, &reaction.name, over, &mut diagnostics);
    }
    for binding in &reaction.entries {
        if binding.name == "rate_law" {
            diagnostics.push(rate_law_error(
                reaction,
                "`rate_law` is not read by the reaction lowering; rename the binding to `rate`",
            ));
        }
    }
    let rates: Vec<&Binding> = reaction
        .entries
        .iter()
        .filter(|binding| binding.name == "rate")
        .collect();
    if rates.len() > 1 {
        diagnostics.push(rate_law_error(
            reaction,
            "reaction declares more than one `rate` binding",
        ));
    }
    if let Some(rate) = rates.first() {
        check_rate_law(world, reaction, &dimensions, &rate.value, &mut diagnostics);
    }
    diagnostics
}

/// Checks a reaction's `rate` binding, either a typed rate-law call or a plain
/// expression with the dimension of the reaction's rate constant.
fn check_rate_law(
    world: &World,
    reaction: &Reaction,
    dimensions: &BTreeMap<String, Dimension>,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    // An invalid stoichiometric coefficient is reported by the stoichiometry
    // pass, which also owns the rate constant's order.
    let Some(order) = reaction_order(reaction) else {
        return;
    };
    if let ExprKind::Call { callee, args } = &value.kind {
        check_rate_law_call(
            world,
            reaction,
            dimensions,
            order,
            callee,
            args,
            diagnostics,
        );
        return;
    }
    let Some(expected) = rate_constant_dimension(order) else {
        diagnostics.push(rate_law_error(
            reaction,
            &format!("reaction order {order} is too large to compute a rate-constant dimension"),
        ));
        return;
    };
    let expected_unit = rate_constant_unit(order);
    match expression_dimension_with(value, dimensions) {
        Ok(Some(found)) if found != expected => {
            let mut diagnostic = error(
                &reaction.name,
                DiagnosticKind::BindingDimension {
                    binding: "rate".to_string(),
                    expected,
                    found,
                },
                format!(
                    "`rate` has dimension `{found}`; a reaction of order {order} needs a `{expected_unit}` rate law"
                ),
            );
            diagnostic.fill_span(value.span);
            diagnostics.push(diagnostic);
        }
        Ok(_) => {}
        Err(problem) => report_value_error(&reaction.name, "binding `rate`", problem, diagnostics),
    }
}

fn check_rate_law_call(
    world: &World,
    reaction: &Reaction,
    dimensions: &BTreeMap<String, Dimension>,
    order: i64,
    callee: &Expr,
    args: &[Argument],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let ExprKind::Ident(law) = &callee.kind else {
        diagnostics.push(rate_law_error(
            reaction,
            "the `rate` law must call a named law, e.g. `arrhenius(...)`",
        ));
        return;
    };
    match law.as_str() {
        "arrhenius" => check_arrhenius(reaction, dimensions, order, args, diagnostics),
        "mass_action" => check_mass_action(reaction, dimensions, order, args, diagnostics),
        "michaelis_menten" => check_michaelis_menten(world, reaction, dimensions, args, diagnostics),
        other => diagnostics.push(error(
            &reaction.name,
            DiagnosticKind::UnknownRateLaw {
                name: other.to_string(),
            },
            format!(
                "unknown rate law `{other}`; expected `arrhenius`, `mass_action`, `michaelis_menten`, or a dimensioned rate expression"
            ),
        )),
    }
}

fn check_arrhenius(
    reaction: &Reaction,
    dimensions: &BTreeMap<String, Dimension>,
    order: i64,
    args: &[Argument],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let Some(expected) = rate_constant_dimension(order) else {
        diagnostics.push(rate_law_error(
            reaction,
            &format!("reaction order {order} is too large to compute a rate-constant dimension"),
        ));
        return;
    };
    let expected_unit = rate_constant_unit(order);
    let energy = *parse_unit("J/mol")
        .expect("the activation-energy unit is valid")
        .dimension();
    let temperature = *parse_unit("K")
        .expect("the temperature unit is valid")
        .dimension();
    let mut has_a = false;
    let mut has_ea = reaction
        .entries
        .iter()
        .any(|binding| binding.name == "activation_energy");
    for argument in args {
        let Argument::Named { name, value } = argument else {
            diagnostics.push(rate_law_error(
                reaction,
                "`arrhenius` arguments must be named, e.g. `A: 1.0<1/s>`",
            ));
            continue;
        };
        match name.as_str() {
            "A" => {
                has_a = true;
                check_law_argument(
                    reaction,
                    "`arrhenius` argument `A`",
                    value,
                    expected,
                    &expected_unit,
                    dimensions,
                    diagnostics,
                );
            }
            "Ea" => {
                has_ea = true;
                if let ExprKind::Ident(reference) = &value.kind
                    && !reaction
                        .entries
                        .iter()
                        .any(|binding| binding.name == *reference)
                {
                    let mut diagnostic = error(
                        &reaction.name,
                        DiagnosticKind::UndefinedReference {
                            name: reference.clone(),
                        },
                        format!(
                            "`arrhenius` argument `Ea` names unknown reaction binding `{reference}`"
                        ),
                    );
                    diagnostic.fill_span(value.span);
                    diagnostics.push(diagnostic);
                    continue;
                }
                check_law_argument(
                    reaction,
                    "`arrhenius` argument `Ea`",
                    value,
                    energy,
                    "J/mol",
                    dimensions,
                    diagnostics,
                );
            }
            "T" => check_law_argument(
                reaction,
                "`arrhenius` argument `T`",
                value,
                temperature,
                "K",
                dimensions,
                diagnostics,
            ),
            other => diagnostics.push(rate_law_error(
                reaction,
                &format!(
                    "`arrhenius` argument `{other}` is not recognized (expected `A`, `Ea` or `T`)"
                ),
            )),
        }
    }
    if !has_a {
        diagnostics.push(rate_law_error(
            reaction,
            "`arrhenius` needs a pre-exponential factor `A`",
        ));
    }
    if !has_ea {
        diagnostics.push(rate_law_error(
            reaction,
            "`arrhenius` needs `Ea` or an `activation_energy` binding",
        ));
    }
    // The checker can type an Arrhenius law, but the reaction lowering only
    // builds mass-action and Michaelis-Menten rates. Report the unsupported
    // law at check time rather than letting it pass and fail later.
    diagnostics.push(rate_law_error(
        reaction,
        "`arrhenius` is not supported by the reaction lowering; use `mass_action` or `michaelis_menten`",
    ));
}

fn check_mass_action(
    reaction: &Reaction,
    dimensions: &BTreeMap<String, Dimension>,
    order: i64,
    args: &[Argument],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let Some(expected) = rate_constant_dimension(order) else {
        diagnostics.push(rate_law_error(
            reaction,
            &format!("reaction order {order} is too large to compute a rate-constant dimension"),
        ));
        return;
    };
    let expected_unit = rate_constant_unit(order);
    if args.len() != 1 {
        diagnostics.push(rate_law_error(
            reaction,
            if args.is_empty() {
                "`mass_action` needs a rate constant `k`"
            } else {
                "`mass_action` needs exactly one rate constant `k`"
            },
        ));
        return;
    }
    match &args[0] {
        Argument::Named { name, value }
            if matches!(name.as_str(), "k" | "rate" | "rate_constant") =>
        {
            let construct = format!("`mass_action` argument `{name}`");
            check_law_argument(
                reaction,
                &construct,
                value,
                expected,
                &expected_unit,
                dimensions,
                diagnostics,
            );
            check_positive_law_argument(reaction, &construct, value, diagnostics);
        }
        Argument::Named { name, .. } => diagnostics.push(rate_law_error(
            reaction,
            &format!("`mass_action` argument `{name}` is not recognized (expected `k`)"),
        )),
        Argument::Positional(value) => {
            let construct = "`mass_action` argument `k`";
            check_law_argument(
                reaction,
                construct,
                value,
                expected,
                &expected_unit,
                dimensions,
                diagnostics,
            );
            check_positive_law_argument(reaction, construct, value, diagnostics);
        }
    }
}

fn check_michaelis_menten(
    world: &World,
    reaction: &Reaction,
    dimensions: &BTreeMap<String, Dimension>,
    args: &[Argument],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let vmax = *parse_unit("mol/(m³*s)")
        .expect("the Michaelis-Menten rate unit is valid")
        .dimension();
    let km = *parse_unit("mol/m³")
        .expect("the Michaelis-Menten concentration unit is valid")
        .dimension();
    let mut has_vmax = false;
    let mut has_km = false;
    let mut has_substrate = false;
    for argument in args {
        let Argument::Named { name, value } = argument else {
            diagnostics.push(rate_law_error(
                reaction,
                "`michaelis_menten` arguments must be named, e.g. `Vmax: 1.0<mol/(m³*s)>`",
            ));
            continue;
        };
        match name.as_str() {
            "Vmax" => {
                has_vmax = true;
                check_law_argument(
                    reaction,
                    "`michaelis_menten` argument `Vmax`",
                    value,
                    vmax,
                    "mol/(m³*s)",
                    dimensions,
                    diagnostics,
                );
                check_positive_law_argument(
                    reaction,
                    "`michaelis_menten` argument `Vmax`",
                    value,
                    diagnostics,
                );
            }
            "Km" => {
                has_km = true;
                check_law_argument(
                    reaction,
                    "`michaelis_menten` argument `Km`",
                    value,
                    km,
                    "mol/m³",
                    dimensions,
                    diagnostics,
                );
                check_positive_law_argument(
                    reaction,
                    "`michaelis_menten` argument `Km`",
                    value,
                    diagnostics,
                );
            }
            "substrate" => {
                has_substrate = true;
                match &value.kind {
                    ExprKind::Ident(name) => {
                        if !world.declares_species(name)
                            && world.species(name).is_none()
                            && !world.fields.contains_key(name)
                        {
                            let mut diagnostic = error(
                                &reaction.name,
                                DiagnosticKind::UndefinedReference { name: name.clone() },
                                format!(
                                    "`michaelis_menten` substrate `{name}` is not a declared species"
                                ),
                            );
                            diagnostic.fill_span(value.span);
                            diagnostics.push(diagnostic);
                        }
                    }
                    _ => diagnostics.push(rate_law_error(
                        reaction,
                        "`michaelis_menten` argument `substrate` must name a species",
                    )),
                }
            }
            other => diagnostics.push(rate_law_error(
                reaction,
                &format!(
                    "`michaelis_menten` argument `{other}` is not recognized (expected `Vmax`, `Km` or `substrate`)"
                ),
            )),
        }
    }
    if !has_vmax {
        diagnostics.push(rate_law_error(reaction, "`michaelis_menten` needs `Vmax`"));
    }
    if !has_km {
        diagnostics.push(rate_law_error(reaction, "`michaelis_menten` needs `Km`"));
    }
    if !has_substrate {
        diagnostics.push(rate_law_error(
            reaction,
            "`michaelis_menten` needs a `substrate` species",
        ));
    }
}

/// Rejects a literal rate-law argument that is zero, negative or non-finite;
/// the reaction lowering requires positive rate constants, `Vmax` and `Km`.
fn check_positive_law_argument(
    reaction: &Reaction,
    construct: &str,
    value: &Expr,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if let Some(magnitude) = evaluate_constant(value, &BTreeMap::new())
        && !(magnitude.is_finite() && magnitude > 0.0)
    {
        diagnostics.push(rate_law_error(
            reaction,
            &format!("{construct} must be positive and finite, found `{magnitude}`"),
        ));
    }
}

fn check_law_argument(
    reaction: &Reaction,
    construct: &str,
    value: &Expr,
    expected: Dimension,
    expected_unit: &str,
    dimensions: &BTreeMap<String, Dimension>,
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    match expression_dimension_with(value, dimensions) {
        Ok(Some(found)) if found != expected => {
            let mut diagnostic = error(
                &reaction.name,
                DiagnosticKind::BindingDimension {
                    binding: "rate".to_string(),
                    expected,
                    found,
                },
                format!("{construct} has dimension `{found}`; expected `{expected_unit}`"),
            );
            diagnostic.fill_span(value.span);
            diagnostics.push(diagnostic);
        }
        Ok(_) => {}
        Err(problem) => report_value_error(&reaction.name, construct, problem, diagnostics),
    }
}

fn rate_law_error(reaction: &Reaction, detail: &str) -> CheckDiagnostic {
    error(
        &reaction.name,
        DiagnosticKind::RateLaw {
            detail: detail.to_string(),
        },
        detail,
    )
}

/// The reaction order used to type its rate constant: the sum of the reactant
/// stoichiometric coefficients, matching the lowering's order. Returns `None`
/// when a coefficient is not a positive integer, because the stoichiometry
/// pass owns that diagnostic.
fn reaction_order(reaction: &Reaction) -> Option<i64> {
    let mut total = 0_i64;
    for term in &reaction.reactants {
        let coefficient = match &term.coefficient {
            None => 1,
            Some(text) => match text.parse::<i64>() {
                Ok(value) if value > 0 => value,
                _ => return None,
            },
        };
        total = total.saturating_add(coefficient);
    }
    Some(total)
}

fn rate_constant_dimension(order: i64) -> Option<Dimension> {
    if order < 0 {
        return None;
    }
    let per_second = Dimension::dimensionless().div(&Dimension::base(Base::Time))?;
    if order == 1 {
        return Some(per_second);
    }
    let volume_per_mole = Dimension::base(Base::Length)
        .pow(Rational::integer(3))?
        .div(&Dimension::base(Base::Amount))?;
    let factor = volume_per_mole.pow(Rational::integer(order.checked_sub(1)?))?;
    factor.mul(&per_second)
}

fn rate_constant_unit(order: i64) -> String {
    match order {
        0 => "mol/(m³*s)".to_string(),
        1 => "1/s".to_string(),
        _ => format!("(m³/mol)^{}/s", order - 1),
    }
}

fn check_bindings_in(
    declaration: &str,
    phase: Option<&str>,
    bindings: &[Binding],
    known: &[TypedName],
    dimensions: &BTreeMap<String, Dimension>,
) -> Vec<CheckDiagnostic> {
    let context = phase
        .map(|phase| format!(" in phase `{phase}`"))
        .unwrap_or_default();
    let mut diagnostics = Vec::new();
    for binding in bindings {
        let Some(spec) = known.iter().find(|spec| spec.name == binding.name) else {
            continue;
        };
        let expected = parse_unit(spec.unit).expect("declared binding units are valid");
        match expression_dimension_with(&binding.value, dimensions) {
            Ok(Some(found)) if found != *expected.dimension() => {
                let mut diagnostic = error(
                    declaration,
                    DiagnosticKind::BindingDimension {
                        binding: binding.name.clone(),
                        expected: *expected.dimension(),
                        found,
                    },
                    format!(
                        "binding `{}`{context} has dimension `{found}` but needs a `{}` quantity",
                        binding.name, spec.unit
                    ),
                );
                diagnostic.fill_span(binding.value.span);
                diagnostics.push(diagnostic);
            }
            Ok(_) => {}
            Err(problem) => report_value_error(
                declaration,
                &format!("binding `{}`{context}", binding.name),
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
    expression_dimension_with(expr, &BTreeMap::new())
}

/// The dimension of a scalar value expression, resolving identifiers from
/// `dimensions` when their dimensions are known.
fn expression_dimension_with(
    expr: &Expr,
    dimensions: &BTreeMap<String, Dimension>,
) -> Result<Option<Dimension>, ValueError> {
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
        } => expression_dimension_with(expr, dimensions),
        ExprKind::Unary { .. } => Err(ValueError::new(ValueErrorKind::Shape(
            "must be a numeric scalar".to_string(),
        ))),
        ExprKind::String(_) | ExprKind::InterpolatedString(_) => Err(ValueError::new(
            ValueErrorKind::Shape("must be a quantity, not a string".to_string()),
        )),
        ExprKind::Binary { op, lhs, rhs } => binary_dimension(*op, lhs, rhs, dimensions),
        ExprKind::Ident(name) => Ok(dimensions.get(name).copied()),
        ExprKind::Call { .. } | ExprKind::Member { .. } | ExprKind::Index { .. } => Ok(None),
        _ => Ok(None),
    };
    result.map_err(|mut error| {
        if error.span.is_none() {
            error.span = Some(expr.span);
        }
        error
    })
}

fn binary_dimension(
    op: BinOp,
    lhs: &Expr,
    rhs: &Expr,
    dimensions: &BTreeMap<String, Dimension>,
) -> Result<Option<Dimension>, ValueError> {
    match op {
        BinOp::Add | BinOp::Sub => {
            let left = expression_dimension_with(lhs, dimensions)?;
            let right = expression_dimension_with(rhs, dimensions)?;
            match (left, right) {
                (Some(left), Some(right)) if left != right => Err(ValueError::new(
                    ValueErrorKind::Dimensional(format!("cannot combine `{left}` and `{right}`")),
                )),
                (Some(dimension), _) | (None, Some(dimension)) => Ok(Some(dimension)),
                (None, None) => Ok(None),
            }
        }
        BinOp::Mul | BinOp::Div | BinOp::Pow => {
            let Some(left) = expression_dimension_with(lhs, dimensions)? else {
                return Ok(None);
            };
            let dimension = match op {
                BinOp::Mul | BinOp::Div => {
                    let Some(right) = expression_dimension_with(rhs, dimensions)? else {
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
        BinOp::Mod => {
            let left = expression_dimension_with(lhs, dimensions)?;
            let right = expression_dimension_with(rhs, dimensions)?;
            match (left, right) {
                (Some(left), Some(right))
                    if left.is_dimensionless() && right.is_dimensionless() =>
                {
                    Ok(Some(Dimension::dimensionless()))
                }
                (Some(left), Some(right)) => Err(ValueError::new(ValueErrorKind::Dimensional(
                    format!("modulo requires dimensionless operands, found `{left}` and `{right}`"),
                ))),
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// A literal quantity's magnitude in SI units, when it is a literal.
pub(super) fn si_magnitude(expr: &Expr) -> Option<f64> {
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

pub(super) fn numeric_value(expr: &Expr) -> Option<f64> {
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
