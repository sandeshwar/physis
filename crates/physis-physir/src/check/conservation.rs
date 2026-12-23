//! `conserves` claims: each must be supported by a genuine divergence or a
//! time derivative of the conserved density.

use physis_core::{Dimension, parse_unit};
use physis_syntax::ast::Law;

use crate::calculus::Equation;
use crate::check::balance::{divergences, has_time_derivative};
use crate::check::world::{error, warning};
use crate::check::{CheckDiagnostic, DiagnosticKind};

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
    let time = Dimension::base(physis_core::Base::Time);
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

        let matching_divergence = found
            .iter()
            .any(|form| form.dimension == density_rate || form.flux_dimension() == flux);
        let matching_time_derivative = equations.iter().any(|equation| {
            (has_time_derivative(&equation.lhs) || has_time_derivative(&equation.rhs))
                && equation.lhs.dimension() == density_rate
                && equation.rhs.dimension() == density_rate
        });
        if matching_divergence || matching_time_derivative {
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
