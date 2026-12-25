//! `conserves` claims: each must be supported by a genuine divergence of the
//! claimed flux, with the sign a conservation balance requires, or by a
//! zero-flux time derivative of the conserved density.

use physis_core::{Base, Dimension, parse_unit};
use physis_syntax::ast::Law;

use crate::calculus::{Equation, Term, TermKind};
use crate::check::balance::divergences;
use crate::check::world::{error, warning};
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
    /// The sign of the time derivative of the conserved density, if any.
    rate: Option<Sign>,
    /// The signs of the divergences that carry the claimed flux.
    matching: Vec<Sign>,
    /// Whether a non-zero additive term is neither the density rate nor a
    /// divergence.
    source: bool,
}

/// Checks every `conserves` clause of a law against its translated equations.
pub(crate) fn check_conservation(
    law: &Law,
    equations: &[Equation],
    diagnostics: &mut Vec<CheckDiagnostic>,
) {
    if law.conserves.is_empty() {
        return;
    }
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

        if balances.iter().any(|balance| !balance.matching.is_empty()) {
            if !balances.iter().any(has_matching_sign) {
                diagnostics.push(error(
                    &law.name,
                    DiagnosticKind::ConservationSign {
                        quantity: quantity.clone(),
                    },
                    format!(
                        "`conserves {quantity}` has the flux divergence with the same sign as the conserved-density time derivative; write the balance as ∂ρ/∂t + ∇·J = source"
                    ),
                ));
            }
            continue;
        }

        if balances.iter().any(|balance| balance.rate.is_some()) {
            if balances
                .iter()
                .any(|balance| balance.rate.is_some() && balance.source)
            {
                diagnostics.push(error(
                    &law.name,
                    DiagnosticKind::ConservationSource {
                        quantity: quantity.clone(),
                    },
                    format!(
                        "`conserves {quantity}` has a non-zero source or sink with no divergence of the claimed flux `{flux}`; a source is not a strict conservation law"
                    ),
                ));
            }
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

/// Whether an equation carries a matching flux divergence with the balance
/// sign, or a steady (no density rate) conservation balance.
fn has_matching_sign(balance: &Balance) -> bool {
    if balance.matching.is_empty() {
        return false;
    }
    match balance.rate {
        Some(rate) => balance.matching.iter().any(|sign| *sign != rate),
        None => true,
    }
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
        if derivative.is_some() && term.dimension() == density_rate {
            balance.rate = derivative;
        }
        let mut divergences = Vec::new();
        signed_divergences(term, sign, &mut divergences);
        for (divergence, divergence_sign) in &divergences {
            if flux_dimension(divergence) == flux {
                balance.matching.push(*divergence_sign);
            }
        }
        let is_divergence = !divergences.is_empty();
        if derivative.is_none() && !is_divergence && !term.is_zero() {
            balance.source = true;
        }
    }
    balance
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
