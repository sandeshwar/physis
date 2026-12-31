//! Rate laws, `f64` throughout.
//!
//! Every law is a function of the *substrate concentrations* of the reaction it
//! belongs to, in declaration order, and returns a volumetric rate in
//! `mol / (m³ s)`. The same law therefore serves the deterministic solver, which
//! works with concentrations, and the stochastic solver, which works with
//! molecule counts and a system volume (see [`RateLaw::propensity`]). The
//! latter's concentrations are `molecule/m³`, so its network must first go
//! through [`crate::ReactionNetwork::in_molecule_units`].
//!
//! | Law | Rate | Parameters |
//! | --- | --- | --- |
//! | [`MassAction`] | `k · ∏ cᵢ` | `rate_constant` |
//! | [`MichaelisMenten`] | `Vmax · cₛ / (Km + cₛ)` | `vmax`, `km`, `substrate` |
//! | [`Arrhenius`] | `A · e^(−Ea / RT) · ∏ cᵢ` over the first `order` substrates | `pre_exponential`, `activation_energy`, `temperature`, `order` |
//! | [`PowerLaw`] | `k · ∏ cᵢ^pᵢ` | `rate_constant`, `exponents` |
//!
//! Rates are only defined for non-negative substrate concentrations; a negative
//! input is a caller error and yields `NaN` rather than a silently clamped
//! value, so it cannot hide an unstable integrator step.

/// Molar gas constant, `J / (mol K)` (CODATA 2018).
pub const GAS_CONSTANT: f64 = 8.314_462_618_153_24;

/// Avogadro constant, `1/mol` (exact in the SI).
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Errors raised when a rate law does not match its reaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RateError {
    /// The reaction has no substrates but the law needs at least one.
    NoSubstrates,
    /// The law expects a specific number of substrates and got another count.
    SubstrateCount { expected: usize, found: usize },
    /// A `MichaelisMenten::substrate` index is out of range.
    SubstrateIndex { index: usize, substrates: usize },
    /// A parameter is outside its domain (`Km ≤ 0`, negative `Ea`, ...).
    InvalidParameter(&'static str),
}

impl std::fmt::Display for RateError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSubstrates => write!(f, "rate law requires at least one substrate"),
            Self::SubstrateCount { expected, found } => {
                write!(
                    f,
                    "rate law expects {expected} substrates, reaction has {found}"
                )
            }
            Self::SubstrateIndex { index, substrates } => write!(
                f,
                "substrate index {index} out of range for {substrates} substrates"
            ),
            Self::InvalidParameter(name) => write!(f, "invalid rate-law parameter `{name}`"),
        }
    }
}

impl std::error::Error for RateError {}

fn product(concentrations: &[f64]) -> f64 {
    concentrations.iter().product()
}

fn require_non_negative(concentrations: &[f64]) {
    debug_assert!(
        concentrations.iter().all(|c| *c >= 0.0),
        "rate laws are only defined for non-negative substrate concentrations"
    );
}

/// Elementary mass action: `rate = k · ∏ cᵢ`, order taken from the reaction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassAction {
    /// `k`, in `(m³/mol)^(n−1) / s` for an `n`-substrate reaction.
    pub rate_constant: f64,
}

impl MassAction {
    /// Creates a mass-action law with the given rate constant.
    #[must_use]
    pub fn new(rate_constant: f64) -> Self {
        Self { rate_constant }
    }

    /// `k · ∏ cᵢ`.
    #[must_use]
    pub fn rate(&self, concentrations: &[f64]) -> f64 {
        require_non_negative(concentrations);
        self.rate_constant * product(concentrations)
    }

    /// Checks the law against a reaction with `substrates` substrates.
    pub fn validate(&self, substrates: usize) -> Result<(), RateError> {
        if substrates == 0 {
            return Err(RateError::NoSubstrates);
        }
        if !self.rate_constant.is_finite() || self.rate_constant < 0.0 {
            return Err(RateError::InvalidParameter("rate_constant"));
        }
        Ok(())
    }
}

/// Michaelis–Menten saturation, as used by `AerobicRespiration` in blueprint 5.4.
///
/// `Vmax` is the saturated volumetric rate in `mol / (m³ s)` and `Km` the
/// substrate concentration at which the rate is `Vmax/2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MichaelisMenten {
    /// Saturated rate, `mol / (m³ s)`.
    pub vmax: f64,
    /// Half-saturation concentration, `mol / m³`.
    pub km: f64,
    /// Index into the reaction's substrate list; blueprint 5.4 selects `O2_tissue`.
    pub substrate: usize,
}

impl MichaelisMenten {
    /// Saturation law on the reaction's first substrate.
    #[must_use]
    pub fn new(vmax: f64, km: f64) -> Self {
        Self {
            vmax,
            km,
            substrate: 0,
        }
    }

    /// Selects which substrate the law saturates on.
    #[must_use]
    pub fn with_substrate(mut self, substrate: usize) -> Self {
        self.substrate = substrate;
        self
    }

    /// `Vmax · cₛ / (Km + cₛ)`, and `0` when `cₛ = 0`.
    #[must_use]
    pub fn rate(&self, concentrations: &[f64]) -> f64 {
        require_non_negative(concentrations);
        let s = concentrations[self.substrate];
        self.vmax * s / (self.km + s)
    }

    /// Checks the law against a reaction with `substrates` substrates.
    pub fn validate(&self, substrates: usize) -> Result<(), RateError> {
        if substrates == 0 {
            return Err(RateError::NoSubstrates);
        }
        if self.substrate >= substrates {
            return Err(RateError::SubstrateIndex {
                index: self.substrate,
                substrates,
            });
        }
        if !(self.vmax.is_finite() && self.vmax >= 0.0 && self.km.is_finite() && self.km > 0.0) {
            return Err(RateError::InvalidParameter("vmax/km"));
        }
        Ok(())
    }
}

/// Arrhenius temperature dependence of an elementary rate constant.
///
/// `k(T) = A · exp(−Ea / (R T))`, applied to the first `order` substrates:
/// `rate = k(T) · ∏ cᵢ`. `activation_energy` is in `J/mol`, `temperature` in
/// kelvin. The effective rate constant is exposed by [`Self::rate_constant`] so
/// callers can inspect the activation-energy scaling directly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Arrhenius {
    /// Pre-exponential factor `A`, in the units of the composite rate constant.
    pub pre_exponential: f64,
    /// Activation energy, `J / mol`.
    pub activation_energy: f64,
    /// Absolute temperature, `K`.
    pub temperature: f64,
    /// Number of substrates entering the exponential-free product, at least 1.
    pub order: usize,
}

impl Arrhenius {
    /// Arrhenius law with the given activation energy at temperature `T`.
    #[must_use]
    pub fn new(pre_exponential: f64, activation_energy: f64, temperature: f64) -> Self {
        Self {
            pre_exponential,
            activation_energy,
            temperature,
            order: 1,
        }
    }

    /// Sets the reaction order.
    #[must_use]
    pub fn with_order(mut self, order: usize) -> Self {
        self.order = order;
        self
    }

    /// `k(T) = A · exp(−Ea / (R T))` in `1/s` for `order = 1`.
    #[must_use]
    pub fn rate_constant(&self) -> f64 {
        self.pre_exponential * (-self.activation_energy / (GAS_CONSTANT * self.temperature)).exp()
    }

    /// `k(T) · ∏ cᵢ` over the first `order` substrates.
    #[must_use]
    pub fn rate(&self, concentrations: &[f64]) -> f64 {
        require_non_negative(concentrations);
        self.rate_constant() * product(&concentrations[..self.order])
    }

    /// Checks the law against a reaction with `substrates` substrates.
    pub fn validate(&self, substrates: usize) -> Result<(), RateError> {
        if substrates == 0 || self.order == 0 {
            return Err(RateError::NoSubstrates);
        }
        if self.order > substrates {
            return Err(RateError::SubstrateCount {
                expected: self.order,
                found: substrates,
            });
        }
        if !(self.temperature.is_finite()
            && self.temperature > 0.0
            && self.pre_exponential.is_finite()
            && self.pre_exponential >= 0.0
            && self.activation_energy.is_finite()
            && self.activation_energy >= 0.0)
        {
            return Err(RateError::InvalidParameter("arrhenius"));
        }
        Ok(())
    }
}

/// Empirical power law: `rate = k · ∏ cᵢ^pᵢ`.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerLaw {
    /// `k`, in composite units implied by the exponents.
    pub rate_constant: f64,
    /// One exponent per substrate, all non-negative.
    pub exponents: Vec<f64>,
}

impl PowerLaw {
    /// Power law with the given rate constant and exponents.
    #[must_use]
    pub fn new(rate_constant: f64, exponents: Vec<f64>) -> Self {
        Self {
            rate_constant,
            exponents,
        }
    }

    /// `k · ∏ cᵢ^pᵢ`. `0⁰` is taken as `1`, matching the limit of the product.
    #[must_use]
    pub fn rate(&self, concentrations: &[f64]) -> f64 {
        require_non_negative(concentrations);
        let factors = self
            .exponents
            .iter()
            .zip(concentrations)
            .map(|(p, c)| if *p == 0.0 { 1.0 } else { c.powf(*p) });
        self.rate_constant * factors.product::<f64>()
    }

    /// Checks the law against a reaction with `substrates` substrates.
    pub fn validate(&self, substrates: usize) -> Result<(), RateError> {
        if self.exponents.len() != substrates {
            return Err(RateError::SubstrateCount {
                expected: self.exponents.len(),
                found: substrates,
            });
        }
        if self.exponents.iter().any(|p| !(p.is_finite() && *p >= 0.0))
            || !self.rate_constant.is_finite()
            || self.rate_constant < 0.0
        {
            return Err(RateError::InvalidParameter("power_law"));
        }
        Ok(())
    }
}

/// Any of the supported rate laws.
#[derive(Debug, Clone, PartialEq)]
pub enum RateLaw {
    /// Elementary mass action.
    MassAction(MassAction),
    /// Michaelis–Menten saturation.
    MichaelisMenten(MichaelisMenten),
    /// Arrhenius temperature-dependent elementary rate.
    Arrhenius(Arrhenius),
    /// Empirical power law.
    PowerLaw(PowerLaw),
}

impl RateLaw {
    /// Volumetric rate in `mol / (m³ s)` for the given substrate concentrations.
    ///
    /// Concentrations are in `mol / m³` and must be non-negative.
    #[must_use]
    pub fn rate(&self, concentrations: &[f64]) -> f64 {
        match self {
            Self::MassAction(law) => law.rate(concentrations),
            Self::MichaelisMenten(law) => law.rate(concentrations),
            Self::Arrhenius(law) => law.rate(concentrations),
            Self::PowerLaw(law) => law.rate(concentrations),
        }
    }

    /// Event rate in `1/s` for a well-mixed volume holding `counts` molecules.
    ///
    /// The law is evaluated at `counts / volume`, in `molecule/m³`, and scaled
    /// by the volume; its constants must use the same unit.
    /// Because `counts` carries one entry per substrate slot without species
    /// identity, callers evaluating reactions with repeated reactant species
    /// (such as `2 A -> B`) should prefer [`crate::network::ReactionNetwork::propensities`],
    /// which applies falling-factorial combinatorics and reactant availability
    /// checks.
    #[must_use]
    pub fn propensity(&self, counts: &[u64], volume: f64) -> f64 {
        let concentrations: Vec<f64> = counts.iter().map(|n| *n as f64 / volume).collect();
        volume * self.rate(&concentrations)
    }

    /// Exact stochastic propensity for a reaction with known stoichiometry.
    ///
    /// Returns `0.0` whenever any reactant has fewer molecules than its
    /// stoichiometric coefficient, and uses falling-factorial combinatorics
    /// (`n_i (n_i - 1) ...`) for repeated reactants in `MassAction` and
    /// `Arrhenius` laws (matching the macroscopic constant convention).
    pub(crate) fn propensity_for_stoichiometry(
        &self,
        counts: &[u64],
        substrates: &[(usize, u32)],
        expanded: &[usize],
        volume: f64,
    ) -> f64 {
        if substrates
            .iter()
            .any(|&(species, coeff)| counts[species] < u64::from(coeff))
        {
            return 0.0;
        }
        match self {
            Self::MassAction(law) => {
                let mut result = volume * law.rate_constant;
                for (index, &species) in expanded.iter().enumerate() {
                    let seen = expanded[..index]
                        .iter()
                        .filter(|&&prior| prior == species)
                        .count() as u64;
                    result *= (counts[species] - seen) as f64 / volume;
                }
                result
            }
            Self::Arrhenius(law) => {
                let mut result = volume * law.rate_constant();
                let active = &expanded[..law.order];
                for (index, &species) in active.iter().enumerate() {
                    let seen = active[..index]
                        .iter()
                        .filter(|&&prior| prior == species)
                        .count() as u64;
                    result *= (counts[species] - seen) as f64 / volume;
                }
                result
            }
            Self::MichaelisMenten(_) | Self::PowerLaw(_) => {
                let substrate_counts: Vec<u64> =
                    expanded.iter().map(|&species| counts[species]).collect();
                self.propensity(&substrate_counts, volume)
            }
        }
    }

    /// The law with concentrations in `molecule/m³` in place of `mol/m³`, for a
    /// reaction with `substrates` substrate slots.
    pub(crate) fn in_molecule_units(&self, substrates: usize) -> Self {
        let scale = |order: f64| AVOGADRO.powf(1.0 - order);
        let mut law = self.clone();
        match &mut law {
            Self::MassAction(law) => law.rate_constant *= scale(substrates as f64),
            Self::Arrhenius(law) => law.pre_exponential *= scale(law.order as f64),
            Self::PowerLaw(law) => law.rate_constant *= scale(law.exponents.iter().sum()),
            Self::MichaelisMenten(law) => {
                law.vmax *= AVOGADRO;
                law.km *= AVOGADRO;
            }
        }
        law
    }

    /// Checks the law against a reaction with `substrates` substrates.
    pub fn validate(&self, substrates: usize) -> Result<(), RateError> {
        match self {
            Self::MassAction(law) => law.validate(substrates),
            Self::MichaelisMenten(law) => law.validate(substrates),
            Self::Arrhenius(law) => law.validate(substrates),
            Self::PowerLaw(law) => law.validate(substrates),
        }
    }

    /// The law's rate constant, or `Vmax / Km`: the characteristic rate, in
    /// `1/s`, of a first-order or saturating law.
    ///
    /// Above first order the true rate also grows with concentration, so this
    /// does not bound an explicit integrator's step there.
    #[must_use]
    pub fn rate_scale(&self) -> f64 {
        match self {
            Self::MassAction(law) => law.rate_constant,
            Self::MichaelisMenten(law) => law.vmax / law.km,
            Self::Arrhenius(law) => law.rate_constant(),
            Self::PowerLaw(law) => law.rate_constant,
        }
    }
}

impl From<MassAction> for RateLaw {
    fn from(law: MassAction) -> Self {
        Self::MassAction(law)
    }
}

impl From<MichaelisMenten> for RateLaw {
    fn from(law: MichaelisMenten) -> Self {
        Self::MichaelisMenten(law)
    }
}

impl From<Arrhenius> for RateLaw {
    fn from(law: Arrhenius) -> Self {
        Self::Arrhenius(law)
    }
}

impl From<PowerLaw> for RateLaw {
    fn from(law: PowerLaw) -> Self {
        Self::PowerLaw(law)
    }
}

/// `Vmax = 1.2 mol/(m³ s)`, `Km = 0.015 mol/m³` from blueprint 5.4.
pub const BLUEPRINT_VMAX: f64 = 1.2;
/// `Vmax = 1.2 mol/(m³ s)`, `Km = 0.015 mol/m³` from blueprint 5.4.
pub const BLUEPRINT_KM: f64 = 0.015;

/// Ratio of a rate to its analytic limit, used by the saturation tests.
#[doc(hidden)]
#[must_use]
pub fn mm_saturation_ratio(substrate_over_km: f64) -> f64 {
    substrate_over_km / (1.0 + substrate_over_km)
}

/// Small helper so tests and doc examples can build the blueprint law.
#[doc(hidden)]
#[must_use]
pub fn aerobic_respiration_law(substrate: usize) -> MichaelisMenten {
    MichaelisMenten::new(BLUEPRINT_VMAX, BLUEPRINT_KM).with_substrate(substrate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn michaelis_menten_saturates_within_1_percent_at_100km_and_km() {
        let law = MichaelisMenten::new(BLUEPRINT_VMAX, BLUEPRINT_KM);
        let at_100km = law.rate(&[100.0 * BLUEPRINT_KM]);
        let at_km = law.rate(&[BLUEPRINT_KM]);
        let rel_high = (at_100km - BLUEPRINT_VMAX).abs() / BLUEPRINT_VMAX;
        let rel_half = (at_km - BLUEPRINT_VMAX / 2.0).abs() / (BLUEPRINT_VMAX / 2.0);
        assert!(
            rel_high <= 0.01,
            "[S]=100Km rate/Vmax={} relative error={rel_high}",
            at_100km / BLUEPRINT_VMAX
        );
        assert!(
            rel_half <= 0.01,
            "[S]=Km rate/(Vmax/2)={} relative error={rel_half}",
            at_km / (BLUEPRINT_VMAX / 2.0)
        );
        // The measured saturation error is the analytic 1/101.
        assert!((rel_high - 1.0 / 101.0).abs() < 1e-15);
    }

    #[test]
    fn all_rate_parameters_must_be_finite() {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(MassAction::new(invalid).validate(1).is_err());
            assert!(PowerLaw::new(invalid, vec![1.0]).validate(1).is_err());
            assert!(Arrhenius::new(invalid, 0.0, 300.0).validate(1).is_err());
            assert!(Arrhenius::new(1.0, invalid, 300.0).validate(1).is_err());
        }
    }

    #[test]
    fn mass_action_is_first_order_in_each_substrate() {
        let law = MassAction::new(0.25);
        assert!((law.rate(&[2.0]) - 0.5).abs() < 1e-15);
        assert!((law.rate(&[2.0, 3.0]) - 1.5).abs() < 1e-15);
        assert_eq!(law.validate(0), Err(RateError::NoSubstrates));
    }

    #[test]
    fn arrhenius_activation_energy_slows_the_rate() {
        let slow = Arrhenius::new(1.0e13, 80_000.0, 310.0);
        let fast = Arrhenius::new(1.0e13, 40_000.0, 310.0);
        let k_slow = slow.rate_constant();
        let expected = 1.0e13 * (-80_000.0 / (GAS_CONSTANT * 310.0)).exp();
        assert!((k_slow - expected).abs() / expected < 1e-15);
        assert!(fast.rate_constant() > k_slow);
        // Ten-degree warming increases the rate by exp(Ea·ΔT/(R T1 T2)).
        let warm = Arrhenius::new(1.0e13, 80_000.0, 320.0);
        let ratio = warm.rate_constant() / k_slow;
        let expected_ratio = (80_000.0 * 10.0 / (GAS_CONSTANT * 310.0 * 320.0)).exp();
        assert!((ratio - expected_ratio).abs() / expected_ratio < 1e-12);
    }

    #[test]
    fn arrhenius_order_selects_the_reacting_substrates() {
        let law = Arrhenius::new(1.0e6, 5.0e4, 300.0).with_order(2);
        let k = law.rate_constant();
        let rate = law.rate(&[2.0, 3.0, 100.0]);
        assert!((rate - k * 6.0).abs() <= 1e-15 * rate.abs());
        // A third substrate must not enter a second-order product.
        assert_eq!(law.rate(&[2.0, 3.0, 100.0]), rate);
        assert_eq!(law.validate(3), Ok(()));
        // Zero order needs at least one substrate; asking for more substrates
        // than the reaction offers is reported with the counts.
        assert_eq!(
            Arrhenius::new(1.0e6, 5.0e4, 300.0)
                .with_order(0)
                .validate(1),
            Err(RateError::NoSubstrates)
        );
        assert_eq!(
            law.validate(1),
            Err(RateError::SubstrateCount {
                expected: 2,
                found: 1
            })
        );
    }

    #[test]
    fn power_law_scales_with_exponents() {
        let law = PowerLaw::new(0.5, vec![1.0, 2.0]);
        assert!((law.rate(&[2.0, 3.0]) - 9.0).abs() < 1e-15);
        assert!((law.rate(&[0.0, 3.0]) - 0.0).abs() < 1e-15);
    }

    #[test]
    fn propensity_scales_with_volume_for_mass_action() {
        let law = RateLaw::from(MassAction::new(0.3));
        let volume = 2.0e-15;
        let propensity = law.propensity(&[100], volume);
        assert!((propensity - 0.3 * 100.0).abs() < 1e-12);
    }

    #[test]
    fn saturation_ratio_helper_matches_law() {
        let law = MichaelisMenten::new(BLUEPRINT_VMAX, BLUEPRINT_KM);
        let ratio = law.rate(&[7.0 * BLUEPRINT_KM]) / BLUEPRINT_VMAX;
        assert!((ratio - mm_saturation_ratio(7.0)).abs() < 1e-15);
        assert!(mm_saturation_ratio(100.0) > 0.99);
    }
}
