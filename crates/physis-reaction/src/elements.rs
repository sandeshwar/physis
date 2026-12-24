//! Element conservation accounting for reaction networks.
//!
//! A stoichiometrically balanced reaction preserves every element, so the
//! total amount of each element in a closed network is constant. This module
//! parses a species formula such as `C6H12O6` into per-element atom counts and
//! computes the element totals of a concentration vector.
//!
//! ```
//! use physis_reaction::elements::{Formula, element_totals};
//!
//! let formulas = [Formula::parse("C2H4").unwrap(), Formula::parse("C2H4").unwrap()];
//! let totals = element_totals(&formulas, &[1.0, 2.0]);
//! assert_eq!(totals["C"], 6.0);
//! assert_eq!(totals["H"], 12.0);
//! ```

use std::collections::BTreeMap;

use crate::network::ReactionNetwork;

/// Element counts of one molecule, parsed from a chemical formula.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Formula {
    atoms: BTreeMap<String, u32>,
}

impl Formula {
    /// Parses a formula such as `C6H12O6` into element counts.
    ///
    /// Returns `None` when the text is not a formula (an element starts with an
    /// uppercase ASCII letter, optionally followed by a lowercase letter and a
    /// decimal count).
    #[must_use]
    pub fn parse(text: &str) -> Option<Self> {
        let mut atoms = BTreeMap::new();
        let mut chars = text.chars().peekable();
        while let Some(first) = chars.next() {
            if !first.is_ascii_uppercase() {
                return None;
            }
            let mut element = String::from(first);
            if let Some(next) = chars.peek().copied()
                && next.is_ascii_lowercase()
                && let Some(next) = chars.next()
            {
                element.push(next);
            }
            let mut digits = String::new();
            while let Some(digit) = chars.peek().copied() {
                if digit.is_ascii_digit() {
                    digits.push(digit);
                    chars.next();
                } else {
                    break;
                }
            }
            let count = if digits.is_empty() {
                1
            } else {
                digits.parse::<u32>().ok()?
            };
            *atoms.entry(element).or_insert(0) += count;
        }
        if atoms.is_empty() {
            None
        } else {
            Some(Self { atoms })
        }
    }

    /// Builds a formula from an explicit atom table, e.g. for tests.
    #[must_use]
    pub fn from_atoms(atoms: impl IntoIterator<Item = (String, u32)>) -> Self {
        Self {
            atoms: atoms.into_iter().collect(),
        }
    }

    /// Element counts per molecule, keyed by element symbol.
    #[must_use]
    pub fn atoms(&self) -> &BTreeMap<String, u32> {
        &self.atoms
    }

    /// Number of atoms of `element` in one molecule.
    #[must_use]
    pub fn atom_count(&self, element: &str) -> u32 {
        self.atoms.get(element).copied().unwrap_or(0)
    }

    /// True when the formula carries no atoms (a zero-atom energy carrier such
    /// as the blueprint's `ATP`, or an unknown species).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.atoms.is_empty()
    }
}

/// Total amount of each element in a state vector, in the state's unit times
/// the formula's atom count (for example mol/m³ of element).
///
/// `formulas[i]` describes species `i`; a missing formula contributes nothing.
#[must_use]
pub fn element_totals(formulas: &[Formula], state: &[f64]) -> BTreeMap<String, f64> {
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    for (formula, amount) in formulas.iter().zip(state) {
        for (element, count) in formula.atoms() {
            *totals.entry(element.clone()).or_insert(0.0) += f64::from(*count) * amount;
        }
    }
    totals
}

/// Per-element net stoichiometry summed over every reaction in the network.
///
/// A balanced network returns zero for every element.
#[must_use]
pub fn element_imbalance(network: &ReactionNetwork, formulas: &[Formula]) -> BTreeMap<String, i64> {
    let mut imbalance: BTreeMap<String, i64> = BTreeMap::new();
    for reaction in network.reactions() {
        for &(species, delta) in reaction.net() {
            if let Some(formula) = formulas.get(species) {
                for (element, count) in formula.atoms() {
                    *imbalance.entry(element.clone()).or_insert(0) += delta * i64::from(*count);
                }
            }
        }
    }
    imbalance.retain(|_, value| *value != 0);
    imbalance
}

/// Relative drift `|after − before| / scale` for every element in either map.
///
/// `scale` is the larger of the two magnitudes, so a closed network whose
/// element total is zero reports zero drift instead of dividing by zero.
#[must_use]
pub fn relative_drift(
    before: &BTreeMap<String, f64>,
    after: &BTreeMap<String, f64>,
) -> BTreeMap<String, f64> {
    let elements: std::collections::BTreeSet<&String> = before.keys().chain(after.keys()).collect();
    let mut drift = BTreeMap::new();
    for element in elements {
        let start = before.get(element).copied().unwrap_or(0.0);
        let end = after.get(element).copied().unwrap_or(0.0);
        let scale = start.abs().max(end.abs());
        let relative = if scale > 0.0 {
            (end - start).abs() / scale
        } else {
            0.0
        };
        drift.insert(element.clone(), relative);
    }
    drift
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_formulas_with_implicit_and_explicit_counts() {
        let glucose = Formula::parse("C6H12O6").unwrap();
        assert_eq!(glucose.atom_count("C"), 6);
        assert_eq!(glucose.atom_count("H"), 12);
        assert_eq!(glucose.atom_count("O"), 6);
        let water = Formula::parse("H2O").unwrap();
        assert_eq!(water.atom_count("O"), 1);
        assert!(Formula::parse("O2").is_some());
        assert!(Formula::parse("not a formula").is_none());
        assert!(Formula::parse("c6").is_none());
    }

    #[test]
    fn element_totals_sum_concentrations_weighted_by_atom_counts() {
        let formulas = [
            Formula::parse("CO2").unwrap(),
            Formula::parse("H2O").unwrap(),
        ];
        let totals = element_totals(&formulas, &[2.0, 3.0]);
        assert!((totals["C"] - 2.0).abs() < 1e-15);
        assert!((totals["O"] - (2.0 * 2.0 + 3.0)).abs() < 1e-15);
        assert!((totals["H"] - 6.0).abs() < 1e-15);
    }

    #[test]
    fn balanced_reactions_have_zero_element_imbalance() {
        use crate::network::aerobic_respiration;

        let net = aerobic_respiration().unwrap();
        let formulas = [
            Formula::parse("C6H12O6").unwrap(),
            Formula::parse("O2").unwrap(),
            Formula::parse("CO2").unwrap(),
            Formula::parse("H2O").unwrap(),
            Formula::default(),
        ];
        assert!(element_imbalance(&net, &formulas).is_empty());
    }

    #[test]
    fn unbalanced_reaction_reports_the_element() {
        use crate::network::ReactionSpec;

        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(ReactionSpec::new("bad", [("A", 1.0)], [("B", 1.0)]))
            .unwrap();
        let formulas = [Formula::parse("C2").unwrap(), Formula::parse("C3").unwrap()];
        let imbalance = element_imbalance(&net, &formulas);
        assert_eq!(imbalance.get("C"), Some(&1));
    }
}
