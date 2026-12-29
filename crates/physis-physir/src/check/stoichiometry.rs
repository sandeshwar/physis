//! Stoichiometric balance: atoms, molar mass and charge.

use std::collections::{BTreeMap, BTreeSet};

use physis_syntax::ast::{Reaction, StoichTerm};

use crate::check::world::{SpeciesInfo, World, error, warning};
use crate::check::{CheckDiagnostic, DiagnosticKind};

/// Checks one reaction's atom, mass and charge balance.
pub(crate) fn check_reaction(world: &World, reaction: &Reaction) -> Vec<CheckDiagnostic> {
    let mut diagnostics = Vec::new();
    if let Some(over) = &reaction.over {
        super::balance::check_domain_set(world, &reaction.name, over, &mut diagnostics);
    }
    // Missing formula data prevents balancing but never hides an invalid
    // coefficient or an unknown species on the opposite side.
    let reactants = side(world, reaction, &reaction.reactants, &mut diagnostics);
    let products = side(world, reaction, &reaction.products, &mut diagnostics);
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

    if let (Some(left), Some(right)) = (reactants.molar_mass, products.molar_mass)
        && left != right
    {
        diagnostics.push(error(
            &reaction.name,
            DiagnosticKind::MassImbalance {
                reactants: left,
                products: right,
            },
            format!("molar mass is {left} µg/mol on the left and {right} µg/mol on the right"),
        ));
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
                diagnostics.push(warning(
                    &reaction.name,
                    DiagnosticKind::UnknownSpecies {
                        name: term.species.clone(),
                    },
                    format!("unknown species `{}`: atom balance skipped", term.species),
                ));
            }
            complete = false;
            continue;
        };
        accumulate_species(
            species,
            coefficient,
            &mut atoms,
            &mut molar_mass,
            &mut charge,
        );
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
) {
    for (element, count) in &species.atoms {
        let total = coefficient.checked_mul(*count).unwrap_or(i128::MAX);
        let entry = atoms.entry(element.clone()).or_insert(0);
        *entry = entry.saturating_add(total);
    }
    match (species.molar_mass, *molar_mass) {
        (Some(mass), Some(total)) => {
            *molar_mass = coefficient
                .checked_mul(mass)
                .and_then(|scaled| total.checked_add(scaled));
        }
        _ => *molar_mass = None,
    }
    *charge = charge.saturating_add(coefficient.saturating_mul(species.charge));
}

fn coefficient(
    term: &StoichTerm,
    reaction: &str,
    diagnostics: &mut Vec<CheckDiagnostic>,
) -> Option<i128> {
    match &term.coefficient {
        None => Some(1),
        Some(text) => match text.parse::<i128>() {
            Ok(value) => Some(value),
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
