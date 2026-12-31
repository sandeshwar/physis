//! Reaction networks over named species.
//!
//! A [`ReactionNetwork`] is the single description consumed by every solver in
//! this crate: the deterministic one evaluates [`ReactionNetwork::derivatives`],
//! the stochastic ones draw from [`ReactionNetwork::propensities`], and the
//! hybrid bridge uses both on the same object.
//!
//! Species are identified by name only. Stoichiometry is supplied as
//! `(species_name, coefficient)` pairs; coefficients must be non-negative
//! integers, which is what the stoichiometry balancer in `physis-physir`
//! produces and what keeps stochastic events exact. The network expands an
//! integer coefficient `m` into `m` entries of the substrate vector, so a law
//! such as mass action sees `cᵢ^m`.
//!
//! ```
//! use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec};
//!
//! let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
//! net.add_reaction(
//!     ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)])
//!         .with_law(MassAction::new(0.5)),
//! )
//! .unwrap();
//! let d = net.derivatives(&[2.0, 1.0]).unwrap();
//! assert_eq!(d, vec![-1.0, 1.0]);
//! ```

use crate::rate::{RateError, RateLaw};

/// A species in a network.
pub type SpeciesIndex = usize;

/// Errors from building or evaluating a network.
#[derive(Debug, Clone, PartialEq)]
pub enum NetworkError {
    /// The same species name was declared twice.
    DuplicateSpecies(String),
    /// A species name was empty.
    EmptySpeciesName,
    /// A reaction referenced an undeclared species.
    UnknownSpecies(String),
    /// The same reaction name was declared twice.
    DuplicateReaction(String),
    /// A stoichiometric coefficient was negative or fractional.
    BadCoefficient { species: String, coefficient: f64 },
    /// A reaction has neither substrates nor products.
    EmptyReaction(String),
    /// The rate law does not fit the reaction.
    Rate(RateError),
    /// A concentration or count vector has the wrong length.
    VectorLength {
        /// Expected number of species.
        expected: usize,
        /// Supplied length.
        found: usize,
        /// Which vector was wrong, for the message.
        what: &'static str,
    },
    /// A rate law is evaluated at a non-physical concentration or count.
    NonPhysicalInput(&'static str),
    /// A stochastic event would drive a population negative.
    NegativePopulation {
        /// Species name.
        species: String,
        /// Reaction name.
        reaction: String,
    },
    /// A reaction index does not exist.
    UnknownReaction(usize),
    /// The reaction carries a fractional net stoichiometry, so it cannot be
    /// sampled as an integer event.
    NonIntegerStoichiometry(String),
    /// A system volume was zero or negative.
    InvalidVolume(f64),
    /// The kinetics need too many explicit substeps within one step.
    TooStiff {
        /// The operator step, seconds.
        dt: f64,
    },
}

impl std::fmt::Display for NetworkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateSpecies(name) => write!(f, "duplicate species `{name}`"),
            Self::EmptySpeciesName => write!(f, "species names must not be empty"),
            Self::UnknownSpecies(name) => write!(f, "unknown species `{name}`"),
            Self::DuplicateReaction(name) => write!(f, "duplicate reaction `{name}`"),
            Self::BadCoefficient {
                species,
                coefficient,
            } => {
                write!(
                    f,
                    "coefficient {coefficient} for `{species}` is not a non-negative integer"
                )
            }
            Self::EmptyReaction(name) => write!(f, "reaction `{name}` has no species"),
            Self::Rate(err) => write!(f, "rate law mismatch: {err}"),
            Self::VectorLength {
                expected,
                found,
                what,
            } => write!(f, "{what} has length {found}, expected {expected}"),
            Self::NonPhysicalInput(what) => write!(f, "{what} must be finite and non-negative"),
            Self::NegativePopulation { species, reaction } => {
                write!(f, "reaction `{reaction}` would make `{species}` negative")
            }
            Self::UnknownReaction(index) => write!(f, "no reaction with index {index}"),
            Self::NonIntegerStoichiometry(name) => {
                write!(f, "reaction `{name}` does not have integer stoichiometry")
            }
            Self::InvalidVolume(volume) => write!(f, "system volume {volume} must be positive"),
            Self::TooStiff { dt } => write!(
                f,
                "the reactions are too stiff for explicit substepping over a {dt} s step; refine the grid to shorten it"
            ),
        }
    }
}

impl std::error::Error for NetworkError {}

/// One reaction: substrates, products and a rate law.
#[derive(Debug, Clone, PartialEq)]
pub struct Reaction {
    name: String,
    substrates: Vec<(SpeciesIndex, u32)>,
    products: Vec<(SpeciesIndex, u32)>,
    /// Gross per-event demand, including repeated terms and catalysts.
    required: Vec<(SpeciesIndex, u64)>,
    /// Substrate species repeated per stoichiometric coefficient.
    expanded: Vec<SpeciesIndex>,
    /// Net change per species, `products − substrates`.
    net: Vec<(SpeciesIndex, i64)>,
    law: RateLaw,
}

impl Reaction {
    /// Reaction name as declared.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `(species, coefficient)` pairs on the left-hand side.
    #[must_use]
    pub fn substrates(&self) -> &[(SpeciesIndex, u32)] {
        &self.substrates
    }

    /// `(species, coefficient)` pairs on the right-hand side.
    #[must_use]
    pub fn products(&self) -> &[(SpeciesIndex, u32)] {
        &self.products
    }

    /// Net integer change per species, in the order the species were declared.
    #[must_use]
    pub fn net(&self) -> &[(SpeciesIndex, i64)] {
        &self.net
    }

    /// Change of a single species under one event.
    #[must_use]
    pub fn delta(&self, species: SpeciesIndex) -> i64 {
        self.net
            .iter()
            .find(|(index, _)| *index == species)
            .map_or(0, |(_, delta)| *delta)
    }

    /// The rate law.
    #[must_use]
    pub fn law(&self) -> &RateLaw {
        &self.law
    }

    /// Substrate species with each coefficient repeated, in declaration order.
    #[must_use]
    pub fn expanded_substrates(&self) -> &[SpeciesIndex] {
        &self.expanded
    }

    /// Largest number of successive firings possible without replenishment
    /// from other channels. Catalysts must be present for the first firing,
    /// but each event returns them before the next one.
    pub(crate) fn firing_limit(&self, counts: &[u64]) -> u64 {
        let mut limit = u64::MAX;
        for &(kind, needed) in &self.required {
            if counts[kind] < needed {
                return 0;
            }
            let change = self.delta(kind);
            if change < 0 {
                limit = limit.min(1 + (counts[kind] - needed) / change.unsigned_abs());
            }
        }
        limit
    }

    /// True when the reaction leaves the total molecule count unchanged.
    #[must_use]
    pub fn preserves_total_molecules(&self) -> bool {
        self.net.iter().map(|(_, delta)| *delta).sum::<i64>() == 0
    }
}

/// Declaration of a reaction before it is resolved against a network.
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionSpec {
    /// Reaction name, unique within the network.
    pub name: String,
    /// Left-hand side as `(species, coefficient)`.
    pub reactants: Vec<(String, f64)>,
    /// Right-hand side as `(species, coefficient)`.
    pub products: Vec<(String, f64)>,
    /// Rate law; defaults to unit mass action when omitted.
    pub law: RateLaw,
    /// Optional substrate species for [`crate::MichaelisMenten`], resolved by name.
    pub substrate: Option<String>,
}

impl ReactionSpec {
    /// Builds a reaction from name, reactants and products.
    pub fn new<R, P, S>(name: &str, reactants: R, products: P) -> Self
    where
        R: IntoIterator<Item = (S, f64)>,
        P: IntoIterator<Item = (S, f64)>,
        S: Into<String>,
    {
        Self {
            name: name.to_owned(),
            reactants: reactants.into_iter().map(|(s, c)| (s.into(), c)).collect(),
            products: products.into_iter().map(|(s, c)| (s.into(), c)).collect(),
            law: RateLaw::from(crate::rate::MassAction::new(1.0)),
            substrate: None,
        }
    }

    /// Sets the rate law.
    #[must_use]
    pub fn with_law<L: Into<RateLaw>>(mut self, law: L) -> Self {
        self.law = law.into();
        self
    }

    /// Names the substrate a Michaelis–Menten law saturates on.
    #[must_use]
    pub fn with_substrate(mut self, species: &str) -> Self {
        self.substrate = Some(species.to_owned());
        self
    }
}

/// A named set of reactions over named species.
#[derive(Debug, Clone, PartialEq)]
pub struct ReactionNetwork {
    species: Vec<String>,
    reactions: Vec<Reaction>,
}

impl ReactionNetwork {
    /// Builds a network with no reactions.
    pub fn new<S: Into<String>>(
        species: impl IntoIterator<Item = S>,
    ) -> Result<Self, NetworkError> {
        let mut names: Vec<String> = Vec::new();
        for name in species {
            let name = name.into();
            if name.is_empty() {
                return Err(NetworkError::EmptySpeciesName);
            }
            if names.contains(&name) {
                return Err(NetworkError::DuplicateSpecies(name));
            }
            names.push(name);
        }
        Ok(Self {
            species: names,
            reactions: Vec::new(),
        })
    }

    /// Declared species names in index order.
    #[must_use]
    pub fn species(&self) -> &[String] {
        &self.species
    }

    /// Index of a species by name.
    #[must_use]
    pub fn species_index(&self, name: &str) -> Option<SpeciesIndex> {
        self.species.iter().position(|s| s == name)
    }

    /// Reactions in declaration order.
    #[must_use]
    pub fn reactions(&self) -> &[Reaction] {
        &self.reactions
    }

    /// Index of a reaction by name.
    #[must_use]
    pub fn reaction_index(&self, name: &str) -> Option<usize> {
        self.reactions.iter().position(|r| r.name == name)
    }

    /// Number of species.
    #[must_use]
    pub fn species_count(&self) -> usize {
        self.species.len()
    }

    /// Resolves and appends a reaction, returning its index.
    pub fn add_reaction(&mut self, mut spec: ReactionSpec) -> Result<usize, NetworkError> {
        if self.reactions.iter().any(|r| r.name == spec.name) {
            return Err(NetworkError::DuplicateReaction(spec.name));
        }
        if spec.reactants.is_empty() && spec.products.is_empty() {
            return Err(NetworkError::EmptyReaction(spec.name));
        }

        let resolve = |side: &[(String, f64)]| -> Result<Vec<(SpeciesIndex, u32)>, NetworkError> {
            let mut out = Vec::with_capacity(side.len());
            for (name, coeff) in side {
                let index = self
                    .species_index(name)
                    .ok_or_else(|| NetworkError::UnknownSpecies(name.clone()))?;
                let rounded = coeff.round();
                if !(coeff.is_finite() && *coeff >= 0.0)
                    || (coeff - rounded).abs() > 1e-12
                    || rounded > f64::from(u32::MAX)
                {
                    return Err(NetworkError::BadCoefficient {
                        species: name.clone(),
                        coefficient: *coeff,
                    });
                }
                out.push((index, rounded as u32));
            }
            Ok(out)
        };
        let substrates = resolve(&spec.reactants)?;
        let products = resolve(&spec.products)?;

        let expanded: Vec<SpeciesIndex> = substrates
            .iter()
            .flat_map(|(index, coeff)| std::iter::repeat_n(*index, *coeff as usize))
            .collect();

        if let RateLaw::MichaelisMenten(_) = spec.law
            && let Some(substrate) = &spec.substrate
        {
            let position = expanded
                .iter()
                .position(|s| self.species[*s] == *substrate)
                .ok_or_else(|| NetworkError::UnknownSpecies(substrate.clone()))?;
            if let RateLaw::MichaelisMenten(law) = &mut spec.law {
                law.substrate = position;
            }
        }
        spec.law
            .validate(expanded.len())
            .map_err(NetworkError::Rate)?;

        let mut net: Vec<(SpeciesIndex, i64)> = Vec::new();
        for (index, coeff) in &products {
            let delta = i64::from(*coeff);
            match net.iter_mut().find(|(s, _)| s == index) {
                Some(entry) => entry.1 += delta,
                None => net.push((*index, delta)),
            }
        }
        for (index, coeff) in &substrates {
            let delta = -i64::from(*coeff);
            match net.iter_mut().find(|(s, _)| s == index) {
                Some(entry) => entry.1 += delta,
                None => net.push((*index, delta)),
            }
        }
        net.retain(|(_, delta)| *delta != 0);
        net.sort_unstable_by_key(|(index, _)| *index);

        let mut needed = vec![0_u64; self.species.len()];
        for &(kind, coefficient) in &substrates {
            needed[kind] += u64::from(coefficient);
        }
        let required = needed
            .into_iter()
            .enumerate()
            .filter(|&(_, n)| n > 0)
            .collect();
        self.reactions.push(Reaction {
            required,
            name: spec.name,
            substrates,
            products,
            expanded,
            net,
            law: spec.law,
        });
        Ok(self.reactions.len() - 1)
    }

    /// Returns an open network in which each named reservoir species
    /// participates in the rate law but is restored after every reaction.
    /// Use the original reactions to account for exchange with the reservoirs.
    #[must_use]
    pub fn with_buffers(mut self, reservoirs: &[SpeciesIndex]) -> Self {
        for reaction in &mut self.reactions {
            reaction.net.retain(|(kind, _)| !reservoirs.contains(kind));
            reaction
                .products
                .retain(|(kind, _)| !reservoirs.contains(kind));
            reaction.products.extend(
                reaction
                    .substrates
                    .iter()
                    .filter(|(kind, _)| reservoirs.contains(kind))
                    .copied(),
            );
        }
        self
    }

    /// The same kinetics with concentrations in `molecule/m³` in place of
    /// `mol/m³`: what the solvers that count molecules evaluate.
    ///
    /// ```
    /// use physis_reaction::{AVOGADRO, MassAction, ReactionNetwork, ReactionSpec};
    ///
    /// let mut net = ReactionNetwork::new(["A", "B", "C"]).unwrap();
    /// net.add_reaction(
    ///     ReactionSpec::new("bind", [("A", 1.0), ("B", 1.0)], [("C", 1.0)])
    ///         .with_law(MassAction::new(1.0e3)), // m³/(mol s)
    /// )
    /// .unwrap();
    /// let (c, volume) = (1.0e-3, 1.0e-18);
    /// let count = (c * AVOGADRO * volume).round() as u64;
    /// let events = net.clone().in_molecule_units().propensities(&[count, count, 0], volume).unwrap()[0];
    /// let moles = net.reaction_rates(&[c, c, 0.0])[0] * volume;
    /// assert!((events / (moles * AVOGADRO) - 1.0).abs() < 1e-2);
    /// ```
    #[must_use]
    pub fn in_molecule_units(mut self) -> Self {
        for reaction in &mut self.reactions {
            reaction.law = reaction.law.in_molecule_units(reaction.expanded.len());
        }
        self
    }

    /// Net stoichiometry matrix, indexed `[species][reaction]`.
    #[must_use]
    pub fn stoichiometry(&self) -> Vec<Vec<f64>> {
        let mut matrix = vec![vec![0.0; self.reactions.len()]; self.species.len()];
        for (j, reaction) in self.reactions.iter().enumerate() {
            for &(species, delta) in &reaction.net {
                matrix[species][j] = delta as f64;
            }
        }
        matrix
    }

    fn check_concentrations(&self, concentrations: &[f64]) -> Result<(), NetworkError> {
        if concentrations.len() != self.species.len() {
            return Err(NetworkError::VectorLength {
                expected: self.species.len(),
                found: concentrations.len(),
                what: "concentration vector",
            });
        }
        if concentrations.iter().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(NetworkError::NonPhysicalInput("concentrations"));
        }
        Ok(())
    }

    /// Volumetric rate of every reaction at the given concentrations.
    #[must_use]
    pub fn reaction_rates(&self, concentrations: &[f64]) -> Vec<f64> {
        let mut rates = vec![0.0; self.reactions.len()];
        self.rates_into(concentrations, &mut rates);
        rates
    }

    /// [`Self::reaction_rates`] into a caller's buffer.
    pub(crate) fn rates_into(&self, concentrations: &[f64], rates: &mut [f64]) {
        for (reaction, rate) in self.reactions.iter().zip(rates) {
            let mut few = [0.0; 16];
            let many;
            let expanded = &reaction.expanded;
            let substrates = if let Some(few) = few.get_mut(..expanded.len()) {
                for (value, &index) in few.iter_mut().zip(expanded) {
                    *value = concentrations[index];
                }
                &*few
            } else {
                many = (expanded.iter().map(|&index| concentrations[index])).collect::<Vec<_>>();
                &many[..]
            };
            *rate = reaction.law.rate(substrates);
        }
    }

    /// Validates a concentration vector: right length, finite, non-negative.
    pub fn check_state(&self, concentrations: &[f64]) -> Result<(), NetworkError> {
        self.check_concentrations(concentrations)
    }

    /// `dc/dt` for the given concentration vector.
    pub fn derivatives(&self, concentrations: &[f64]) -> Result<Vec<f64>, NetworkError> {
        self.check_concentrations(concentrations)?;
        let rates = self.reaction_rates(concentrations);
        let mut derivative = vec![0.0; self.species.len()];
        for (reaction, rate) in self.reactions.iter().zip(rates) {
            for &(species, delta) in &reaction.net {
                derivative[species] += delta as f64 * rate;
            }
        }
        Ok(derivative)
    }

    /// Propensity in `1/s` of every reaction for the given molecule counts.
    ///
    /// `volume` is the well-mixed system volume in `m³`; concentrations are
    /// `counts / volume`, in `molecule/m³`, so the rate constants must be too.
    /// [`Self::in_molecule_units`] converts constants given per `mol/m³`.
    pub fn propensities(&self, counts: &[u64], volume: f64) -> Result<Vec<f64>, NetworkError> {
        if counts.len() != self.species.len() {
            return Err(NetworkError::VectorLength {
                expected: self.species.len(),
                found: counts.len(),
                what: "count vector",
            });
        }
        if !(volume.is_finite() && volume > 0.0) {
            return Err(NetworkError::InvalidVolume(volume));
        }
        Ok(self
            .reactions
            .iter()
            .map(|reaction| {
                reaction.law.propensity_for_stoichiometry(
                    counts,
                    &reaction.substrates,
                    &reaction.expanded,
                    volume,
                )
            })
            .collect())
    }

    /// Applies one reaction event to an integer count vector.
    pub fn apply_event(&self, counts: &mut [u64], reaction: usize) -> Result<(), NetworkError> {
        let reaction = self
            .reactions
            .get(reaction)
            .ok_or(NetworkError::UnknownReaction(reaction))?;
        if counts.len() != self.species.len() {
            return Err(NetworkError::VectorLength {
                expected: self.species.len(),
                found: counts.len(),
                what: "count vector",
            });
        }
        for &(species, needed) in &reaction.required {
            if counts[species] < needed {
                return Err(NetworkError::NegativePopulation {
                    species: self.species[species].clone(),
                    reaction: reaction.name.clone(),
                });
            }
        }
        for &(species, delta) in &reaction.net {
            if delta >= 0 {
                counts[species] += delta as u64;
            } else {
                counts[species] -= delta.unsigned_abs();
            }
        }
        Ok(())
    }

    /// Sum of all molecule counts.
    #[must_use]
    pub fn total(counts: &[u64]) -> u64 {
        counts.iter().sum()
    }
}

/// Standard reversible pair `A ⇌ B` with mass-action constants `k1` and `k2`.
pub fn reversible_pair(k1: f64, k2: f64) -> Result<ReactionNetwork, NetworkError> {
    let mut net = ReactionNetwork::new(["A", "B"])?;
    net.add_reaction(
        ReactionSpec::new("forward", [("A", 1.0)], [("B", 1.0)])
            .with_law(crate::rate::MassAction::new(k1)),
    )?;
    net.add_reaction(
        ReactionSpec::new("reverse", [("B", 1.0)], [("A", 1.0)])
            .with_law(crate::rate::MassAction::new(k2)),
    )?;
    Ok(net)
}

/// Blueprint 5.4 `AerobicRespiration`: `Glucose + 6 O2 → 6 CO2 + 6 H2O + 32 ATP`
/// with a Michaelis–Menten law saturating on `O2_tissue`.
pub fn aerobic_respiration() -> Result<ReactionNetwork, NetworkError> {
    let mut net = ReactionNetwork::new(["Glucose", "O2_tissue", "CO2", "H2O", "ATP"])?;
    net.add_reaction(
        ReactionSpec::new(
            "AerobicRespiration",
            [("Glucose", 1.0), ("O2_tissue", 6.0)],
            [("CO2", 6.0), ("H2O", 6.0), ("ATP", 32.0)],
        )
        .with_law(crate::rate::aerobic_respiration_law(0))
        .with_substrate("O2_tissue"),
    )?;
    Ok(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rate::{BLUEPRINT_KM, BLUEPRINT_VMAX, MassAction};

    #[test]
    fn resolves_duplicate_substrate_into_mass_action_order() {
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("dimerise", [("A", 2.0)], [("B", 1.0)])
                .with_law(MassAction::new(0.5)),
        )
        .unwrap();
        let d = net.derivatives(&[3.0, 0.0]).unwrap();
        assert!((d[0] + 9.0).abs() < 1e-12, "2A rate = k c^2, got {}", -d[0]);
        assert!((d[1] - 4.5).abs() < 1e-12);
    }

    #[test]
    fn blueprint_respiration_uses_o2_as_substrate() {
        let net = aerobic_respiration().unwrap();
        let respiration = &net.reactions()[0];
        // Expanded substrate order is [Glucose, O2 x6]; the law must read O2.
        match respiration.law() {
            RateLaw::MichaelisMenten(law) => {
                assert_eq!(law.substrate, 1);
                assert_eq!(
                    net.species()[respiration.expanded_substrates()[law.substrate]],
                    "O2_tissue"
                );
            }
            other => panic!("unexpected law {other:?}"),
        }
        // Saturated at high O2, and Km gives half of Vmax.
        let saturating = [10.0, 100.0 * BLUEPRINT_KM, 0.0, 0.0, 0.0];
        let half = [10.0, BLUEPRINT_KM, 0.0, 0.0, 0.0];
        let rate_sat = net.reaction_rates(&saturating)[0];
        let rate_half = net.reaction_rates(&half)[0];
        assert!((rate_sat / BLUEPRINT_VMAX - 1.0).abs() < 0.01);
        assert!((rate_half / (BLUEPRINT_VMAX * 0.5) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn unknown_species_and_fractional_coefficients_are_rejected() {
        let mut net = ReactionNetwork::new(["A"]).unwrap();
        let unknown = net.add_reaction(ReactionSpec::new("x", [("Q", 1.0)], [("A", 1.0)]));
        assert!(matches!(unknown, Err(NetworkError::UnknownSpecies(_))));
        let fractional = net.add_reaction(
            ReactionSpec::new("y", [("A", 0.5)], [("A", 1.0)]).with_law(MassAction::new(1.0)),
        );
        assert!(matches!(
            fractional,
            Err(NetworkError::BadCoefficient { .. })
        ));
    }

    #[test]
    fn stoichiometry_matrix_matches_net_changes() {
        let net = reversible_pair(2.0, 1.0).unwrap();
        let s = net.stoichiometry();
        assert_eq!(s, vec![vec![-1.0, 1.0], vec![1.0, -1.0]]);
        assert!(
            net.reactions()
                .iter()
                .all(Reaction::preserves_total_molecules)
        );
    }

    #[test]
    fn apply_event_rejects_negative_population() {
        let net = reversible_pair(1.0, 1.0).unwrap();
        let mut counts = [1_u64, 0];
        net.apply_event(&mut counts, 0).unwrap();
        assert_eq!(counts, [0, 1]);
        assert!(matches!(
            net.apply_event(&mut counts, 0),
            Err(NetworkError::NegativePopulation { .. })
        ));
    }

    #[test]
    fn propensities_convert_counts_to_concentrations() {
        let net = reversible_pair(0.4, 0.1).unwrap();
        let a = net.propensities(&[10, 5], 1.0).unwrap();
        assert!((a[0] - 4.0).abs() < 1e-12);
        assert!((a[1] - 0.5).abs() < 1e-12);
        // A first-order propensity is independent of the volume.
        let half_volume = net.propensities(&[10, 5], 0.5).unwrap();
        assert!((half_volume[0] - 4.0).abs() < 1e-12);

        // A bimolecular propensity is inversely proportional to the volume.
        let mut binding = ReactionNetwork::new(["A", "B", "C"]).unwrap();
        binding
            .add_reaction(
                ReactionSpec::new("bind", [("A", 1.0), ("B", 1.0)], [("C", 1.0)])
                    .with_law(MassAction::new(0.4)),
            )
            .unwrap();
        let full = binding.propensities(&[10, 5, 0], 1.0).unwrap()[0];
        let half = binding.propensities(&[10, 5, 0], 0.5).unwrap()[0];
        assert!((full - 20.0).abs() < 1e-12);
        assert!((half - 40.0).abs() < 1e-12);
    }

    #[test]
    fn propensities_apply_combinatorics_and_availability_guards() {
        let mut net = ReactionNetwork::new(["A", "B", "C"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("dimer", [("A", 2.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
        )
        .unwrap();
        net.add_reaction(
            ReactionSpec::new("mm_pair", [("A", 1.0), ("B", 1.0)], [("C", 1.0)])
                .with_law(crate::rate::MichaelisMenten::new(2.0, 1.0).with_substrate(1)),
        )
        .unwrap();
        assert_eq!(net.propensities(&[0, 5, 0], 1.0).unwrap()[0], 0.0);
        assert_eq!(net.propensities(&[1, 5, 0], 1.0).unwrap()[0], 0.0);
        // 2 A -> B: k * n_A * (n_A - 1) / V
        assert!((net.propensities(&[2, 5, 0], 1.0).unwrap()[0] - 1.0).abs() < 1e-12);
        assert!((net.propensities(&[3, 5, 0], 2.0).unwrap()[0] - 1.5).abs() < 1e-12);
        // Michaelis-Menten on B must not fire when co-reactant A is depleted.
        assert_eq!(net.propensities(&[0, 5, 0], 1.0).unwrap()[1], 0.0);
        assert!((net.propensities(&[1, 1, 0], 1.0).unwrap()[1] - 1.0).abs() < 1e-12);
    }
}
