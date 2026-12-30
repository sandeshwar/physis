//! Stoichiometric balance: atoms, molar mass and charge.

use std::collections::{BTreeMap, BTreeSet};

use physis_syntax::ast::{Reaction, StoichTerm};

use crate::check::world::{SpeciesInfo, World, error, warning};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Reaction claims the stoichiometric checker can establish. A reaction's
/// `conserves` clause only makes a stoichiometric statement; `energy` is a
/// law quantity, not a reaction invariant.
const REACTION_CONSERVATIONS: [&str; 3] = ["atoms", "mass", "charge"];

/// Checks one reaction's atom, mass and charge balance, and validates its
/// `conserves` claims.
pub(crate) fn check_reaction(world: &World, reaction: &Reaction) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    let mut claims_mass = false;
    for quantity in &reaction.conserves {
        match quantity.as_str() {
            "atoms" => {}
            "mass" => claims_mass = true,
            "charge" => {}
            _ => diagnostics.push(error(
                &reaction.name,
                DiagnosticKind::ReactionConservation {
                    quantity: quantity.clone(),
                },
                format!(
                    "`conserves {quantity}` is not a reaction stoichiometry invariant; supported reaction claims are `atoms`, `mass` and `charge`"
                ),
            )),
        }
    }
    let claims_balance = reaction
        .conserves
        .iter()
        .any(|quantity| REACTION_CONSERVATIONS.contains(&quantity.as_str()));
    let reactants = side(
        world,
        reaction,
        &reaction.reactants,
        claims_balance,
        &mut diagnostics,
    );
    let products = side(
        world,
        reaction,
        &reaction.products,
        claims_balance,
        &mut diagnostics,
    );
    let (Some(reactants), Some(products)) = (reactants, products) else {
        return diagnostics;
    };

    let elements: BTreeSet<&String> = reactants
        .atoms
        .keys()
        .chain(products.atoms.keys())
        .collect();
    for element in elements {
        let left = reactants.atoms.get(element).copied().unwrap_or(0);
        let right = products.atoms.get(element).copied().unwrap_or(0);
        if left != right {
            diagnostics.push(error(
                &reaction.name,
                DiagnosticKind::AtomImbalance {
                    element: element.to_string(),
                    reactants: left,
                    products: right,
                },
                format!(
                    "element `{element}` has {left} atom(s) on the left and {right} on the right"
                ),
            ));
        }
    }

    match (reactants.molar_mass, products.molar_mass) {
        (Some(left), Some(right)) if left != right => diagnostics.push(error(
            &reaction.name,
            DiagnosticKind::MassImbalance {
                reactants: left,
                products: right,
            },
            format!("molar mass is {left} µg/mol on the left and {right} µg/mol on the right"),
        )),
        (None, _) | (_, None) if claims_mass => {
            let detail = "a species formula contains an element without a tabulated atomic weight";
            diagnostics.push(error(
                &reaction.name,
                DiagnosticKind::UnverifiableBalance {
                    quantity: "mass".to_string(),
                    detail: detail.to_string(),
                },
                format!("claimed `conserves mass` cannot be verified: {detail}"),
            ));
        }
        _ => {}
    }

    if reactants.charge != products.charge {
        diagnostics.push(error(
            &reaction.name,
            DiagnosticKind::ChargeImbalance {
                reactants: reactants.charge,
                products: products.charge,
            },
            format!(
                "charge is {} on the left and {} on the right",
                reactants.charge, products.charge
            ),
        ));
    }

    diagnostics
}

struct Side {
    atoms: BTreeMap<String, i128>,
    molar_mass: Option<i128>,
    charge: i128,
}

fn side(
    world: &World,
    reaction: &Reaction,
    terms: &[StoichTerm],
    claims_balance: bool,
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> Option<Side> {
    let mut atoms = BTreeMap::new();
    let mut molar_mass = Some(0_i128);
    let mut charge = 0_i128;
    let mut complete = true;
    let mut unknown = BTreeSet::new();
    for term in terms {
        let Some(coefficient) = coefficient(term, &reaction.name, diagnostics) else {
            complete = false;
            continue;
        };
        let Some(species) = world.species(&term.species) else {
            if unknown.insert(term.species.clone()) {
                if claims_balance {
                    diagnostics.push(error(
                        &reaction.name,
                        DiagnosticKind::UnknownSpecies {
                            name: term.species.clone(),
                        },
                        format!(
                            "unknown species `{}`: the claimed reaction balance cannot be verified without a formula",
                            term.species
                        ),
                    ));
                } else {
                    diagnostics.push(warning(
                        &reaction.name,
                        DiagnosticKind::UnknownSpecies {
                            name: term.species.clone(),
                        },
                        format!("unknown species `{}`: atom balance skipped", term.species),
                    ));
                }
            }
            complete = false;
            continue;
        };
        if !accumulate_species(
            species,
            coefficient,
            &mut atoms,
            &mut molar_mass,
            &mut charge,
        ) {
            diagnostics.push(error(
                &reaction.name,
                DiagnosticKind::Dimensional {
                    detail: format!(
                        "stoichiometric balance overflowed for species `{}`",
                        term.species
                    ),
                },
                format!(
                    "stoichiometric balance overflowed for species `{}`",
                    term.species
                ),
            ));
            complete = false;
        }
    }
    if complete {
        Some(Side {
            atoms,
            molar_mass,
            charge,
        })
    } else {
        None
    }
}

fn accumulate_species(
    species: &SpeciesInfo,
    coefficient: i128,
    atoms: &mut BTreeMap<String, i128>,
    molar_mass: &mut Option<i128>,
    charge: &mut i128,
) -> bool {
    for (element, count) in &species.atoms {
        let Some(total) = coefficient.checked_mul(*count) else {
            return false;
        };
        let entry = atoms.entry(element.clone()).or_insert(0);
        let Some(sum) = entry.checked_add(total) else {
            return false;
        };
        *entry = sum;
    }
    match (species.molar_mass, *molar_mass) {
        (Some(mass), Some(total)) => {
            *molar_mass = coefficient
                .checked_mul(mass)
                .and_then(|scaled| total.checked_add(scaled));
        }
        _ => *molar_mass = None,
    }
    let Some(scaled_charge) = coefficient.checked_mul(species.charge) else {
        return false;
    };
    let Some(total_charge) = charge.checked_add(scaled_charge) else {
        return false;
    };
    *charge = total_charge;
    true
}

fn coefficient(
    term: &StoichTerm,
    reaction: &str,
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> Option<i128> {
    match &term.coefficient {
        None => Some(1),
        Some(text) => match text.parse::<i128>() {
            Ok(value) if value > 0 => Some(value),
            Ok(value) => {
                diagnostics.push(error(
                    reaction,
                    DiagnosticKind::BadCoefficient { text: text.clone() },
                    format!(
                        "stoichiometric coefficient `{text}` must be a positive integer (found {value})"
                    ),
                ));
                None
            }
            Err(_) => {
                diagnostics.push(error(
                    reaction,
                    DiagnosticKind::BadCoefficient { text: text.clone() },
                    format!("stoichiometric coefficient `{text}` is not an integer"),
                ));
                None
            }
        },
    }
}
