//! `conserves` claims: each must be supported by a genuine divergence of the
//! claimed flux, with the sign a conservation balance requires, or by a
//! zero-flux time derivative of the conserved density.

use std::collections::BTreeSet;

use physis_core::{Base, Dimension, parse_unit};
use physis_syntax::ast::{Law, Stmt};

use crate::calculus::{Equation, Scope, Term, TermKind};
use crate::check::balance::divergences;
use crate::check::world::{World, error, warning};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// The sign of an additive term once an equation is normalised to
/// `left - right == 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sign {
    Positive,
    Negative,
}

impl Sign {
    fn flipped(self) -> Self {
        match self {
            Sign::Positive => Sign::Negative,
            Sign::Negative => Sign::Positive,
        }
    }
}

/// What one equation contributes to a conservation claim.
#[derive(Debug, Default)]
struct Balance {
    /// The signs of time derivatives of the conserved density, if any.
    rates: Vec<Sign>,
    /// The signs of the divergences that carry the claimed flux.
    matching: Vec<Sign>,
    /// Symbols referenced by matching flux divergences.
    flux_symbols: BTreeSet<String>,
    /// Named flux symbols inside matching divergences, when the flux is a
    /// single symbol such as `sigma` or `J`.
    flux_names: Vec<String>,
    /// Non-zero boundary terms (surface integrals or traces) in the equation.
    boundaries: Vec<Boundary>,
    /// Whether a non-zero additive term is neither the density rate nor a
    /// divergence.
    source: bool,
}

/// A boundary term found in a conservation equation.
#[derive(Debug)]
struct Boundary {
    /// The surface the term is integrated or restricted over, when written.
    surface: Option<String>,
    /// Symbols referenced by the boundary flux.
    symbols: BTreeSet<String>,
}

/// One conserved flux a law declares, with the symbols its divergence uses.
#[derive(Debug, Clone)]
pub(crate) struct ConservedFlux {
    /// The conserved quantity, such as `energy` or `momentum`.
    pub(crate) quantity: String,
    /// The canonical flux dimension of the quantity.
    pub(crate) dimension: Dimension,
    /// Symbols referenced by the matching divergence flux, when the flux is
    /// written along with the divergence.
    pub(crate) symbols: BTreeSet<String>,
}

/// Every constructed flux a law's `conserves` clauses declare: the canonical
/// flux dimension of each conserved quantity and the symbols of any matching
/// divergence in the law. Empty when the law has no `conserves` clause or its
/// body does not translate.
pub(crate) fn conserved_fluxes(scope: &Scope, law: &Law) -> Vec<ConservedFlux> {
    if law.conserves.is_empty() {
        return Vec::new();
    }
    let equations = match scope.for_law(law).translate_law(law) {
        Ok(equations) => equations,
        Err(_) => return Vec::new(),
    };
    let mut fluxes = Vec::new();
    for quantity in &law.conserves {
        let Some((_, flux)) = canonical_dimensions(quantity) else {
            continue;
        };
        let mut symbols = BTreeSet::new();
        for equation in &equations {
            collect_divergence_flux_symbols(&equation.lhs, flux, &mut symbols);
            collect_divergence_flux_symbols(&equation.rhs, flux, &mut symbols);
        }
        fluxes.push(ConservedFlux {
            quantity: quantity.clone(),
            dimension: flux,
            symbols,
        });
    }
    fluxes
}

/// Collects the symbols of every divergence whose flux carries `flux`.
fn collect_divergence_flux_symbols(term: &Term, flux: Dimension, out: &mut BTreeSet<String>) {
    match term.kind() {
        TermKind::Divergence(inner) => {
            if flux_dimension(term) == flux {
                out.extend(term_symbols(inner));
            }
            collect_divergence_flux_symbols(inner, flux, out);
        }
        _ => {
            for child in term.kind().children() {
                collect_divergence_flux_symbols(child, flux, out);
            }
        }
    }
}

/// Scope builtins that are not constitutive flux symbols.
const BUILTIN_SYMBOLS: [&str; 5] = ["I", "g", "n_out", "x", "t"];

/// Checks every `conserves` clause of a law against its translated equations.
pub(crate) fn check_conservation(
    world: &World,
    law: &Law,
    equations: &[Equation],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if law.conserves.is_empty() {
        return;
    }
    let is_flux_symbol = |name: &&str| {
        !BUILTIN_SYMBOLS.contains(name)
            || world.fields.contains_key(*name)
            || law
                .body
                .iter()
                .any(|stmt| matches!(stmt, Stmt::Let { name: local, .. } if local == *name))
    };
    let found = divergences(equations);
    let time = Dimension::base(Base::Time);
    for quantity in &law.conserves {
        let Some((density, flux)) = canonical_dimensions(quantity) else {
            diagnostics.push(warning(
                &law.name,
                DiagnosticKind::UnknownConservation {
                    quantity: quantity.clone(),
                },
                format!("no dimension table for conserved quantity `{quantity}`"),
            ));
            continue;
        };
        let density_rate = density.div(&time).unwrap_or(density);
        let balances: Vec<Balance> = equations
            .iter()
            .map(|equation| balance(equation, density_rate, flux))
            .collect();

        let named_fluxes: BTreeSet<&str> = balances
            .iter()
            .flat_map(|balance| balance.flux_names.iter().map(String::as_str))
            .collect();
        if named_fluxes.len() > 1 {
            let names: Vec<&str> = named_fluxes.iter().copied().collect();
            let expected = names[0];
            let found = names[1..].join(", ");
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::ConservationFluxSymbol {
                    quantity: quantity.clone(),
                    expected: expected.to_string(),
                    found: found.clone(),
                },
                format!(
                    "`conserves {quantity}` matches divergences of different named fluxes (`{expected}` and `{found}`); use the same flux symbol"
                ),
            ));
        }

        for boundary in balances.iter().flat_map(|balance| &balance.boundaries) {
            let surface = boundary.surface.as_deref().unwrap_or("the boundary");
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::ConservationBoundary {
                    quantity: quantity.clone(),
                    surface: boundary.surface.clone(),
                },
                format!(
                    "`conserves {quantity}` has a non-zero boundary term on `{surface}`; the checker cannot prove boundary-flux cancellation"
                ),
            ));
            let matching_symbols: BTreeSet<&str> = balances
                .iter()
                .flat_map(|balance| balance.flux_symbols.iter().map(String::as_str))
                .filter(is_flux_symbol)
                .collect();
            let boundary_symbols: BTreeSet<&str> = boundary
                .symbols
                .iter()
                .map(String::as_str)
                .filter(is_flux_symbol)
                .collect();
            if !matching_symbols.is_empty()
                && !boundary_symbols.is_empty()
                && !boundary_symbols
                    .iter()
                    .any(|name| matching_symbols.contains(name))
            {
                let expected = matching_symbols
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
                    .join(", ");
                let found = boundary_symbols
                    .iter()
                    .copied()
                    .collect::<Vec<_>>()
                    .join(", ");
                diagnostics.push(error(
                    &law.name,
                    DiagnosticKind::ConservationFluxSymbol {
                        quantity: quantity.clone(),
                        expected: expected.clone(),
                        found: found.clone(),
                    },
                    format!(
                        "`conserves {quantity}` has a boundary flux `{found}` that is not the flux `{expected}` used in the divergence"
                    ),
                ));
            }
        }

        // Both standard balance sign conventions are valid: `∂ρ/∂t = ∇·σ`
        // with σ = -J, and `∂ρ/∂t + ∇·J = 0`. What is not valid is one
        // equation that mixes several density rates or several matching
        // divergences with contradictory signs.
        if balances
            .iter()
            .any(|balance| signs_conflict(&balance.rates) || signs_conflict(&balance.matching))
        {
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::ConservationSign {
                    quantity: quantity.clone(),
                },
                format!(
                    "`conserves {quantity}` has time derivatives or flux divergences with contradictory signs in one equation; use one density rate and one flux orientation"
                ),
            ));
        }

        // A source or sink is never part of a strict conservation law, even
        // when a matching flux divergence is also present. Auxiliary equations
        // in the same law that carry neither the density rate nor the claimed
        // flux (for example constant checks in the thermal-phase examples) are
        // not conservation balances and are left alone.
        if balances.iter().any(|balance| {
            balance.source && (!balance.rates.is_empty() || !balance.matching.is_empty())
        }) {
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::ConservationSource {
                    quantity: quantity.clone(),
                },
                format!(
                    "`conserves {quantity}` has a non-zero source or sink alongside a conserved-density rate or the claimed flux `{flux}`; a source is not a strict conservation law"
                ),
            ));
        }
        if balances
            .iter()
            .any(|balance| !balance.rates.is_empty() || !balance.matching.is_empty())
        {
            continue;
        }

        if found.is_empty() {
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::ConservationMissing {
                    quantity: quantity.clone(),
                },
                format!(
                    "`conserves {quantity}` has no divergence or conserved-density time derivative"
                ),
            ));
        } else {
            let mut found_dimensions: Vec<Dimension> =
                found.iter().map(|form| form.flux_dimension()).collect();
            found_dimensions.sort();
            found_dimensions.dedup();
            diagnostics.push(error(
                &law.name,
                DiagnosticKind::ConservationFluxMismatch {
                    quantity: quantity.clone(),
                    found: found_dimensions,
                },
                format!(
                    "`conserves {quantity}` expects flux `{flux}` but every divergence carries another quantity"
                ),
            ));
        }
    }
}

/// Whether a list of signs contains both orientations.
fn signs_conflict(signs: &[Sign]) -> bool {
    signs.windows(2).any(|pair| pair[0] != pair[1])
}

/// Collects the density-rate, matching-divergence and source information of one
/// equation.
fn balance(equation: &Equation, density_rate: Dimension, flux: Dimension) -> Balance {
    let mut terms = Vec::new();
    additive_terms(&equation.lhs, Sign::Positive, &mut terms);
    additive_terms(&equation.rhs, Sign::Negative, &mut terms);
    let mut balance = Balance::default();
    for (term, sign) in terms {
        let derivative = time_derivative_sign(term, sign);
        if let Some(derivative) = derivative
            && term.dimension() == density_rate
        {
            balance.rates.push(derivative);
        }
        let mut divergences = Vec::new();
        signed_divergences(term, sign, &mut divergences);
        for (divergence, divergence_sign) in &divergences {
            if flux_dimension(divergence) == flux {
                balance.matching.push(*divergence_sign);
                if let TermKind::Divergence(inner) = divergence.kind() {
                    balance.flux_symbols.extend(term_symbols(inner));
                    if let TermKind::Symbol(name) = inner.kind() {
                        balance.flux_names.push(name.clone());
                    }
                }
            }
        }
        let mut boundaries = Vec::new();
        collect_boundaries(term, &mut boundaries);
        let has_boundary = !boundaries.is_empty();
        balance.boundaries.extend(boundaries);
        let is_divergence = !divergences.is_empty();
        if derivative.is_none() && !is_divergence && !has_boundary && !term.is_zero() {
            balance.source = true;
        }
    }
    balance
}

/// Records every non-zero boundary term (surface integral or surface trace)
/// inside `term`.
fn collect_boundaries(term: &Term, out: &mut Vec<Boundary>) {
    match term.kind() {
        TermKind::Neg(inner) => collect_boundaries(inner, out),
        TermKind::Integral {
            surface,
            integrand,
            measure,
        } => {
            if matches!(measure.as_deref(), Some("dV")) {
                collect_boundaries(integrand, out);
            } else {
                out.push(Boundary {
                    surface: surface.clone(),
                    symbols: term_symbols(integrand),
                });
            }
        }
        TermKind::Restrict { expr, surface } => {
            out.push(Boundary {
                surface: Some(surface.clone()),
                symbols: term_symbols(expr),
            });
        }
        _ => {
            for child in term.kind().children() {
                collect_boundaries(child, out);
            }
        }
    }
}

/// Every symbol referenced by `term`.
pub(crate) fn term_symbols(term: &Term) -> BTreeSet<String> {
    let mut symbols = BTreeSet::new();
    collect_symbols(term, &mut symbols);
    symbols
}

fn collect_symbols(term: &Term, out: &mut BTreeSet<String>) {
    if let TermKind::Symbol(name) = term.kind() {
        out.insert(name.clone());
    }
    for child in term.kind().children() {
        collect_symbols(child, out);
    }
}

/// Flattens `term` into additive terms with their sign in `left - right == 0`.
fn additive_terms<'a>(term: &'a Term, sign: Sign, out: &mut Vec<(&'a Term, Sign)>) {
    match term.kind() {
        TermKind::Neg(inner) => additive_terms(inner, sign.flipped(), out),
        TermKind::Sum(terms) => {
            for child in terms {
                additive_terms(child, sign, out);
            }
        }
        _ => out.push((term, sign)),
    }
}

/// The sign of the first time derivative inside `term`, if it has one.
fn time_derivative_sign(term: &Term, sign: Sign) -> Option<Sign> {
    match term.kind() {
        TermKind::Neg(inner) => time_derivative_sign(inner, sign.flipped()),
        TermKind::Partial { var, .. } if var == "t" => Some(sign),
        TermKind::MaterialDerivative(_) => Some(sign),
        _ => term
            .kind()
            .children()
            .into_iter()
            .find_map(|child| time_derivative_sign(child, sign)),
    }
}

/// Every divergence subterm of `term` with its sign, negation included.
fn signed_divergences<'a>(term: &'a Term, sign: Sign, out: &mut Vec<(&'a Term, Sign)>) {
    match term.kind() {
        TermKind::Neg(inner) => signed_divergences(inner, sign.flipped(), out),
        TermKind::Divergence(inner) => {
            out.push((term, sign));
            signed_divergences(inner, sign, out);
        }
        TermKind::Product(_) | TermKind::Quotient(..) => {}
        _ => {
            for child in term.kind().children() {
                signed_divergences(child, sign, out);
            }
        }
    }
}

/// The dimension of the flux inside a divergence term.
fn flux_dimension(divergence: &Term) -> Dimension {
    let length = Dimension::base(Base::Length);
    divergence
        .dimension()
        .mul(&length)
        .unwrap_or(divergence.dimension())
}

/// The conserved density and flux dimensions for a named invariant.
fn canonical_dimensions(quantity: &str) -> Option<(Dimension, Dimension)> {
    let (density, flux) = match quantity {
        "energy" => ("J/m³", "J/(m²*s)"),
        "momentum" => ("kg/(m²*s)", "Pa"),
        "angular_momentum" | "angular-momentum" => ("kg/(m*s)", "kg/s²"),
        "mass" => ("kg/m³", "kg/(m²*s)"),
        "charge" => ("A*s/m³", "A/m²"),
        "amount" | "moles" | "substance" => ("mol/m³", "mol/(m²*s)"),
        _ => return None,
    };
    Some((dimension(density)?, dimension(flux)?))
}

fn dimension(text: &str) -> Option<Dimension> {
    parse_unit(text).ok().map(|unit| *unit.dimension())
}
