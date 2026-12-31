//! Concentration-aware explicit kinetics for operator-split steps.
//!
//! A caller that alternates transport and reaction hands each cell to
//! [`Kinetics::advance`], which integrates the whole network over the operator
//! step with sub-stepped RK4. Each substep is sized from the cell's own
//! concentrations, so a reaction above first order cannot outrun it, and every
//! reaction advances from the same state, so declaration order does not matter.

use crate::network::{NetworkError, Reaction, ReactionNetwork};

/// Largest `h * speed` of a substep; see [`Kinetics::speed`].
const STEP_LIMIT: f64 = 0.1;
/// Substeps one cell may take per operator step before the kinetics are
/// reported as too stiff for the explicit integrator.
const MAX_SUBSTEPS: usize = 100_000;

/// Largest extent, at most `requested`, that the reactants allow.
///
/// Each reaction has one extent for all participants, and its rate law may
/// depend on only one of the necessary reactants.
pub fn limit_extent(
    reaction: &Reaction,
    requested: f64,
    concentration: impl Fn(usize) -> f64,
) -> f64 {
    if reaction
        .substrates()
        .iter()
        .any(|&(kind, n)| n > 0 && concentration(kind) == 0.0)
    {
        return 0.0;
    }
    let mut extent = requested;
    for &(kind, delta) in reaction.net() {
        if delta < 0 {
            extent = extent.min(concentration(kind) / -delta as f64);
        }
    }
    extent
}

/// Kinetics of one network, with the scratch space to advance many cells.
///
/// Reservoir species are those of [`ReactionNetwork::with_buffers`].
#[derive(Debug, Clone)]
pub struct Kinetics<'a> {
    network: &'a ReactionNetwork,
    /// Species whose own change alters some rate.
    active: Vec<usize>,
    rates: Vec<f64>,
    shifted: Vec<f64>,
    gradient: Vec<f64>,
    response: Vec<f64>,
    combined: Vec<f64>,
    stage: Vec<f64>,
}

impl<'a> Kinetics<'a> {
    /// Prepares the kinetics of `network`.
    #[must_use]
    pub fn new(network: &'a ReactionNetwork) -> Self {
        let reactions = network.reactions();
        let active = (0..network.species_count())
            .filter(|&kind| {
                reactions.iter().any(|r| r.delta(kind) != 0)
                    && reactions
                        .iter()
                        .any(|r| r.expanded_substrates().contains(&kind))
            })
            .collect();
        let zeros = vec![0.0; reactions.len()];
        Self {
            network,
            active,
            rates: zeros.clone(),
            shifted: zeros.clone(),
            gradient: zeros.clone(),
            combined: zeros,
            response: vec![0.0; network.species_count()],
            stage: vec![0.0; network.species_count()],
        }
    }

    /// Advances `state` over `dt` and adds each reaction's extent, in the units
    /// of `state`, to `extents`.
    ///
    /// `reference` is a concentration typical of the problem. It only sets how
    /// close to zero the rate laws are differentiated.
    ///
    /// # Errors
    ///
    /// Rejects an invalid state, a non-finite rate, and kinetics that need more
    /// than 100,000 substeps.
    pub fn advance(
        &mut self,
        state: &mut [f64],
        dt: f64,
        reference: f64,
        extents: &mut [f64],
    ) -> Result<(), NetworkError> {
        self.network.check_state(state)?;
        let mut remaining = dt;
        let mut substeps = 0;
        while remaining > 0.0 {
            substeps += 1;
            let h = self.substep(state, remaining, reference)?;
            if substeps > MAX_SUBSTEPS || h < dt / MAX_SUBSTEPS as f64 {
                return Err(NetworkError::TooStiff { dt });
            }
            self.rk4_step(state, h, extents)?;
            remaining -= h;
        }
        Ok(())
    }

    /// Upper bound, `1/s`, on how fast the kinetics respond at `state`: the
    /// Gershgorin bound on the Jacobian of `dc/dt` over the species that react.
    /// A rate constant alone says nothing for reactions above first order.
    pub(crate) fn speed(&mut self, state: &mut [f64], reference: f64) -> f64 {
        // Derivatives are taken no closer to zero than this, which bounds them
        // for rate laws that are steep there.
        let floor = 1e-6 * state.iter().copied().fold(reference, f64::max);
        self.gradient.fill(0.0);
        for &species in &self.active {
            let own = state[species];
            let at = own.max(floor);
            let delta = 1e-6 * at;
            if delta <= 0.0 {
                continue;
            }
            state[species] = at;
            self.network.rates_into(state, &mut self.rates);
            state[species] = at + delta;
            self.network.rates_into(state, &mut self.shifted);
            state[species] = own;
            for ((sum, high), low) in (self.gradient.iter_mut())
                .zip(&self.shifted)
                .zip(&self.rates)
            {
                *sum += (high - low).abs() / delta;
            }
        }
        self.response.fill(0.0);
        for (reaction, gradient) in self.network.reactions().iter().zip(&self.gradient) {
            for &(species, delta) in reaction.net() {
                self.response[species] += delta.unsigned_abs() as f64 * gradient;
            }
        }
        self.response.iter().copied().fold(0.0, f64::max)
    }

    /// The next substep from `state`, at most `remaining`. It has to resolve
    /// the kinetics where it starts and where an Euler predictor ends, so that
    /// a reactant which builds up within the step cannot outrun it.
    fn substep(
        &mut self,
        state: &mut [f64],
        remaining: f64,
        reference: f64,
    ) -> Result<f64, NetworkError> {
        let fitted = |speed: f64| {
            let count = (remaining / (STEP_LIMIT / speed)).ceil();
            if count > 1.0 {
                remaining / count
            } else {
                remaining
            }
        };
        let speed = self.speed(state, reference);
        if !speed.is_finite() {
            return Err(NetworkError::NonPhysicalInput("reaction rates"));
        }
        let mut h = fitted(speed);
        self.network.rates_into(state, &mut self.combined);
        let mut predicted = std::mem::take(&mut self.stage);
        // Halving reaches the starting state, where the bound holds.
        for _ in 0..64 {
            predicted.copy_from_slice(state);
            apply_extents(self.network, &mut predicted, &self.combined, h, None)?;
            let ahead = self.speed(&mut predicted, reference);
            if h * ahead <= 2.0 * STEP_LIMIT {
                break;
            }
            h = fitted(ahead).min(0.5 * h);
        }
        self.stage = predicted;
        Ok(h)
    }

    /// One classical Runge-Kutta step in reaction extents, bounded at the
    /// intermediate stages too.
    fn rk4_step(
        &mut self,
        state: &mut [f64],
        h: f64,
        extents: &mut [f64],
    ) -> Result<(), NetworkError> {
        let network = self.network;
        network.rates_into(state, &mut self.rates);
        self.combined.copy_from_slice(&self.rates);
        for (step, weight) in [(0.5, 2.0), (0.5, 2.0), (1.0, 1.0)] {
            self.stage.copy_from_slice(state);
            apply_extents(network, &mut self.stage, &self.rates, step * h, None)?;
            network.rates_into(&self.stage, &mut self.rates);
            for (sum, rate) in self.combined.iter_mut().zip(&self.rates) {
                *sum += weight * rate;
            }
        }
        apply_extents(network, state, &self.combined, h / 6.0, Some(extents))
    }

    /// Reacts one cell of molecule counts for `dt` and materialises whole
    /// firings.
    ///
    /// The extents at `counts / volume` are added to `residuals`, one per
    /// reaction; the whole part fires, as far as the reactants allow, and the
    /// fraction is carried. Returns whether anything fired.
    pub(crate) fn fire(
        &mut self,
        counts: &mut [u64],
        volume: f64,
        dt: f64,
        residuals: &mut [f64],
        firings: &mut [u64],
    ) -> Result<bool, NetworkError> {
        let mut state: Vec<f64> = counts.iter().map(|&count| count as f64 / volume).collect();
        let mut extents = vec![0.0; residuals.len()];
        self.advance(&mut state, dt, 1.0 / volume, &mut extents)?;
        let mut any = false;
        for (index, reaction) in self.network.reactions().iter().enumerate() {
            let due = residuals[index] + extents[index] * volume;
            // Keep the rounding remainder only, never inaccessible events.
            residuals[index] = due.fract();
            let fired = (due.floor() as u64).min(reaction.firing_limit(counts));
            if fired == 0 {
                continue;
            }
            for &(kind, delta) in reaction.net() {
                if delta >= 0 {
                    counts[kind] += delta as u64 * fired;
                } else {
                    counts[kind] -= delta.unsigned_abs() * fired;
                }
            }
            firings[index] += fired;
            any = true;
        }
        Ok(any)
    }
}

/// Applies `rates * dt` to `state`, one bounded extent per reaction.
/// Independently clipping species would retain products of reactions that
/// could not take place.
fn apply_extents(
    network: &ReactionNetwork,
    state: &mut [f64],
    rates: &[f64],
    dt: f64,
    mut totals: Option<&mut [f64]>,
) -> Result<(), NetworkError> {
    for (index, reaction) in network.reactions().iter().enumerate() {
        let requested = rates[index] * dt;
        if !requested.is_finite() {
            return Err(NetworkError::NonPhysicalInput("reaction extents"));
        }
        let extent = limit_extent(reaction, requested, |kind| state[kind]);
        for &(kind, delta) in reaction.net() {
            state[kind] = (state[kind] + delta as f64 * extent).max(0.0);
        }
        if let Some(totals) = totals.as_deref_mut() {
            totals[index] += extent;
        }
    }
    network.check_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MassAction, ReactionSpec};

    /// `A + E -> E + C` and `A -> F` compete for A at 100:1, far faster than
    /// the operator step, in either declaration order.
    #[test]
    fn competing_fast_reactions_share_the_reactant_in_any_order() {
        let catalysed = || {
            ReactionSpec::new("fast", [("A", 1.0), ("E", 1.0)], [("E", 1.0), ("C", 1.0)])
                .with_law(MassAction::new(1.0))
        };
        let slow =
            || ReactionSpec::new("slow", [("A", 1.0)], [("F", 1.0)]).with_law(MassAction::new(1.0));
        for specs in [[catalysed(), slow()], [slow(), catalysed()]] {
            let mut network = ReactionNetwork::new(["A", "E", "C", "F"]).unwrap();
            for spec in specs {
                network.add_reaction(spec).unwrap();
            }
            let mut state = [1.0, 100.0, 0.0, 0.0];
            let mut extents = [0.0; 2];
            Kinetics::new(&network)
                .advance(&mut state, 1.0, 1.0, &mut extents)
                .unwrap();
            assert!((state[3] - 1.0 / 101.0).abs() < 1e-5, "{state:?}");
            assert!((extents.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
}
