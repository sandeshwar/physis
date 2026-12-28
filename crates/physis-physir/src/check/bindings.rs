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
use crate::check::world::{World, error};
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
    TypedName {
        name: "atoms",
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
                    if matches!(mode.as_str(), "periodic" | "no_flux"))
                {
                    None
                } else {
                    Some("must be `periodic` or `no_flux`")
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

/// Checks that the known bindings of a material match their dimensions.
pub(crate) fn check_material(material: &Material) -> Vec<CheckDiagnostic> {
    let mut diagnostics = check_bindings(&material.name, &material.entries, MATERIAL_BINDINGS);
    check_text_bindings_in(&material.name, None, &material.entries, &mut diagnostics);
    let material_dimensions = binding_dimensions(&material.entries);
    let material_targets = binding_names(&material.entries);
    diagnostics.extend(check_constitutive(
        &material.name,
        None,
        &material_targets,
        &material_dimensions,
        &material.constitutive,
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
        diagnostics.extend(check_bindings_in(
            &material.name,
            Some(&phase.name),
            &phase.entries,
            MATERIAL_BINDINGS,
        ));
        check_text_bindings_in(
            &material.name,
            Some(&phase.name),
            &phase.entries,
            &mut diagnostics,
        );
        let mut phase_dimensions = material_dimensions.clone();
        phase_dimensions.extend(binding_dimensions(&phase.entries));
        let mut phase_targets = material_targets.clone();
        phase_targets.extend(binding_names(&phase.entries));
        diagnostics.extend(check_constitutive(
            &material.name,
            Some(&phase.name),
            &phase_targets,
            &phase_dimensions,
            &phase.constitutive,
        ));
    }
    diagnostics
}

/// The declared binding names in an entry list.
fn binding_names(entries: &[Binding]) -> std::collections::BTreeSet<String> {
    entries.iter().map(|binding| binding.name.clone()).collect()
}

/// The dimensions the checker knows for a material's bindings: the known
/// material properties plus any binding whose expression is typeable.
fn binding_dimensions(entries: &[Binding]) -> BTreeMap<String, Dimension> {
    let mut dimensions = known_material_dimensions();
    for binding in entries {
        if let Ok(Some(dimension)) = expression_dimension(&binding.value) {
            dimensions.insert(binding.name.clone(), dimension);
        }
    }
    dimensions
}

fn known_material_dimensions() -> BTreeMap<String, Dimension> {
    MATERIAL_BINDINGS
        .iter()
        .filter_map(|spec| {
            let unit = parse_unit(spec.unit).ok()?;
            Some((spec.name.to_string(), *unit.dimension()))
        })
        .collect()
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
    }
    diagnostics
}

/// Checks that the known bindings of a species declaration match their
/// dimensions, and that a species relation names a declared domain.
pub(crate) fn check_species(world: &World, species: &Species) -> Vec<CheckDiagnostic> {
    let mut diagnostics = check_bindings(&species.name, &species.entries, SPECIES_BINDINGS);
    check_text_bindings_in(&species.name, None, &species.entries, &mut diagnostics);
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

/// Checks that the known bindings of a reaction declaration match their
/// dimensions and that any `rate` binding is a typed rate law.
pub(crate) fn check_reaction(world: &World, reaction: &Reaction) -> Vec<CheckDiagnostic> {
    let mut diagnostics = check_bindings(&reaction.name, &reaction.entries, REACTION_BINDINGS);
    check_text_bindings_in(&reaction.name, None, &reaction.entries, &mut diagnostics);
    if let Some(over) = &reaction.over {
        crate::check::balance::check_domain_set(world, &reaction.name, over, &mut diagnostics);
    }
    let dimensions = reaction_dimensions(reaction);
    for rate in reaction
        .entries
        .iter()
        .filter(|binding| matches!(binding.name.as_str(), "rate" | "rate_law"))
    {
        check_rate_law(world, reaction, &dimensions, &rate.value, &mut diagnostics);
    }
    diagnostics
}

/// Dimensions the checker knows for a reaction's bindings: the known
/// `activation_energy` plus any binding whose expression is typeable. A `rate`
/// law may refer to these by name.
fn reaction_dimensions(reaction: &Reaction) -> BTreeMap<String, Dimension> {
    let mut dimensions = BTreeMap::new();
    for spec in REACTION_BINDINGS {
        if let Ok(unit) = parse_unit(spec.unit) {
            dimensions.insert(spec.name.to_string(), *unit.dimension());
        }
    }
    for binding in &reaction.entries {
        if let Ok(Some(dimension)) = expression_dimension_with(&binding.value, &dimensions) {
            dimensions.insert(binding.name.clone(), dimension);
        }
    }
    dimensions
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
    if let ExprKind::Call { callee, args } = &value.kind {
        check_rate_law_call(world, reaction, dimensions, callee, args, diagnostics);
        return;
    }
    let order = reaction_order(reaction);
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
        "arrhenius" => check_arrhenius(reaction, dimensions, args, diagnostics),
        "mass_action" => check_mass_action(reaction, dimensions, args, diagnostics),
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
    args: &[Argument],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let order = reaction_order(reaction);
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
}

fn check_mass_action(
    reaction: &Reaction,
    dimensions: &BTreeMap<String, Dimension>,
    args: &[Argument],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    let order = reaction_order(reaction);
    let Some(expected) = rate_constant_dimension(order) else {
        diagnostics.push(rate_law_error(
            reaction,
            &format!("reaction order {order} is too large to compute a rate-constant dimension"),
        ));
        return;
    };
    let expected_unit = rate_constant_unit(order);
    let mut has_k = false;
    for argument in args {
        match argument {
            Argument::Named { name, value }
                if matches!(name.as_str(), "k" | "rate" | "rate_constant") =>
            {
                has_k = true;
                check_law_argument(
                    reaction,
                    &format!("`mass_action` argument `{name}`"),
                    value,
                    expected,
                    &expected_unit,
                    dimensions,
                    diagnostics,
                );
            }
            Argument::Named { name, .. } => diagnostics.push(rate_law_error(
                reaction,
                &format!("`mass_action` argument `{name}` is not recognized (expected `k`)"),
            )),
            Argument::Positional(value) => {
                has_k = true;
                check_law_argument(
                    reaction,
                    "`mass_action` argument `k`",
                    value,
                    expected,
                    &expected_unit,
                    dimensions,
                    diagnostics,
                );
            }
        }
    }
    if !has_k {
        diagnostics.push(rate_law_error(
            reaction,
            "`mass_action` needs a rate constant `k`",
        ));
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
/// stoichiometric coefficients. An unparseable coefficient falls back to one
/// because the stoichiometry pass reports it separately.
fn reaction_order(reaction: &Reaction) -> i64 {
    reaction
        .reactants
        .iter()
        .map(|term| {
            term.coefficient
                .as_deref()
                .and_then(|text| text.parse::<i64>().ok())
                .filter(|coefficient| *coefficient > 0)
                .unwrap_or(1)
        })
        .fold(0_i64, i64::saturating_add)
        .max(1)
}

fn rate_constant_dimension(order: i64) -> Option<Dimension> {
    let per_second = Dimension::dimensionless().div(&Dimension::base(Base::Time))?;
    if order <= 1 {
        return Some(per_second);
    }
    let volume_per_mole = Dimension::base(Base::Length)
        .pow(Rational::integer(3))?
        .div(&Dimension::base(Base::Amount))?;
    let factor = volume_per_mole.pow(Rational::integer(order.checked_sub(1)?))?;
    factor.mul(&per_second)
}

fn rate_constant_unit(order: i64) -> String {
    if order <= 1 {
        "1/s".to_string()
    } else {
        format!("(m³/mol)^{}/s", order - 1)
    }
}

fn check_bindings(
    declaration: &str,
    bindings: &[Binding],
    known: &[TypedName],
) -> Vec<CheckDiagnostic> {
    check_bindings_in(declaration, None, bindings, known)
}

fn check_bindings_in(
    declaration: &str,
    phase: Option<&str>,
    bindings: &[Binding],
    known: &[TypedName],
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
