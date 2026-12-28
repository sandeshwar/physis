//! Stochastic solvers: Gillespie's direct method and fixed-step tau-leaping.
//!
//! Both work on integer molecule counts for a well-mixed volume. The reaction
//! `j` fires with propensity `a_j = Ω · rate_j(n/Ω)` in `1/s`, and a firing
//! changes counts by the reaction's integer net stoichiometry.
//!
//! # Gillespie direct method
//!
//! Exact sample path of the chemical master equation: the waiting time to the
//! next event is exponential with the total propensity and the reacting channel
//! is chosen with probability `a_j / a₀`. Cost is `O(R)` per event for the
//! linear search over channels.
//!
//! ```
//! use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec, Rng, gillespie_direct};
//!
//! let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
//! net.add_reaction(
//!     ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
//! )
//! .unwrap();
//! let mut rng = Rng::from_seed(7);
//! let run = gillespie_direct(&net, &[1000, 0], 1.0, 1.0, 1_000_000, &mut rng).unwrap();
//! // Deterministic expectation is A(1) = 1000·e^-0.5 ≈ 606.5.
//! assert!((run.final_counts()[0] as f64 - 1000.0 * (-0.5_f64).exp()).abs() < 60.0);
//! ```
//!
//! # Tau-leaping accuracy caveat
//!
//! Tau-leaping is *not* exact. Over a step it freezes the propensities at the
//! start of the step and draws the number of firings of each channel from a
//! Poisson distribution. It is accurate only when `τ` is small enough that the
//! propensities change little over the step; it has no adaptive tau selection
//! and no post-leap negative-population correction beyond halving `τ` and
//! redrawing (the classic simple rejection scheme). Bias grows with the number
//! of molecules per channel per step, so calibrate `τ` against
//! [`gillespie_direct`] for the system at hand; the ensemble-mean agreement test
//! in this module documents the level achieved at `λ ≈ 10`.
//!
//! ```
//! use physis_reaction::{MassAction, ReactionNetwork, ReactionSpec, Rng, tau_leap};
//!
//! let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
//! net.add_reaction(
//!     ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(0.5)),
//! )
//! .unwrap();
//! let mut rng = Rng::from_seed(7);
//! let run = tau_leap(&net, &[1000, 0], 1.0, 1.0, 0.01, &mut rng).unwrap();
//! assert!(run.final_counts()[1] > 0);
//! ```

use crate::network::{NetworkError, ReactionNetwork};
use crate::rng::Rng;
use crate::sampling::{exponential, poisson};

/// Errors from the stochastic solvers.
#[derive(Debug, Clone, PartialEq)]
pub enum StochasticError {
    /// The network rejected the counts, volume or an event.
    Network(NetworkError),
    /// `max_events` was reached before `t_end`.
    EventLimit {
        /// Events drawn so far.
        events: usize,
        /// Simulated time reached.
        time: f64,
    },
    /// A tau-leap step could not avoid negative populations.
    StepRejected {
        /// Time reached before the failure.
        time: f64,
        /// The smallest step size attempted.
        tau: f64,
    },
}

impl std::fmt::Display for StochasticError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Network(err) => write!(f, "network evaluation failed: {err}"),
            Self::EventLimit { events, time } => {
                write!(f, "event limit {events} hit at t={time}")
            }
            Self::StepRejected { time, tau } => {
                write!(f, "tau-leap rejected at t={time} down to tau={tau:e}")
            }
        }
    }
}

impl std::error::Error for StochasticError {}

impl From<NetworkError> for StochasticError {
    fn from(err: NetworkError) -> Self {
        Self::Network(err)
    }
}

/// An exact stochastic sample path, one entry per event.
#[derive(Debug, Clone, PartialEq)]
pub struct SsaTrajectory {
    /// Event times; `times[0]` is `0.0`.
    pub times: Vec<f64>,
    /// Counts after each event; `counts[0]` is the initial state.
    pub counts: Vec<Vec<u64>>,
    /// End of the simulated interval; equals the requested end unless the
    /// system became absorbing first.
    pub end_time: f64,
    /// Whether the system reached an absorbing state before `end_time`.
    pub absorbing: bool,
}

impl SsaTrajectory {
    /// Number of events along the path.
    #[must_use]
    pub fn events(&self) -> usize {
        self.times.len().saturating_sub(1)
    }

    /// Final counts.
    #[must_use]
    pub fn final_counts(&self) -> &[u64] {
        self.counts.last().map_or(&[], Vec::as_slice)
    }

    /// Time-weighted mean of `species` over `[from, end_time]`.
    ///
    /// Returns `0.0` when the window is empty.
    #[must_use]
    pub fn time_average(&self, species: usize, from: f64) -> f64 {
        let (sum, weight) = self.weighted_moments(species, from);
        if weight > 0.0 { sum / weight } else { 0.0 }
    }

    /// Time-weighted variance of `species` over `[from, end_time]`.
    ///
    /// Returns `0.0` when the window is empty.
    #[must_use]
    pub fn time_variance(&self, species: usize, from: f64) -> f64 {
        let (sum, weight) = self.weighted_moments(species, from);
        if weight <= 0.0 {
            return 0.0;
        }
        let mean = sum / weight;
        let mut sq = 0.0;
        for k in 0..self.counts.len() {
            let start = self.times[k].max(from);
            let end = self
                .times
                .get(k + 1)
                .copied()
                .unwrap_or(self.end_time)
                .max(start);
            let x = self.counts[k][species] as f64 - mean;
            sq += (end - start) * x * x;
        }
        sq / weight
    }

    fn weighted_moments(&self, species: usize, from: f64) -> (f64, f64) {
        let mut sum = 0.0;
        let mut weight = 0.0;
        for k in 0..self.counts.len() {
            let start = self.times[k].max(from);
            let end = self
                .times
                .get(k + 1)
                .copied()
                .unwrap_or(self.end_time)
                .max(start);
            let dt = end - start;
            if dt > 0.0 {
                sum += dt * self.counts[k][species] as f64;
                weight += dt;
            }
        }
        (sum, weight)
    }
}

fn total_and_choice(propensities: &[f64], u: f64) -> (f64, Option<usize>) {
    let total: f64 = propensities.iter().sum();
    if !(total.is_finite() && total > 0.0) {
        return (0.0, None);
    }
    let mut threshold = u * total;
    for (index, a) in propensities.iter().enumerate() {
        if threshold < *a {
            return (total, Some(index));
        }
        threshold -= *a;
    }
    // Guard against rounding at the top of the cumulative distribution.
    let last = propensities.iter().rposition(|a| *a > 0.0);
    (total, last)
}

/// Gillespie's direct method from `initial` counts to `t_end`.
///
/// `volume` is the well-mixed system volume in `m³`. Returns
/// [`StochasticError::EventLimit`] rather than silently truncating when more
/// than `max_events` events occur.
pub fn gillespie_direct(
    net: &ReactionNetwork,
    initial: &[u64],
    volume: f64,
    t_end: f64,
    max_events: usize,
    rng: &mut Rng,
) -> Result<SsaTrajectory, StochasticError> {
    let mut counts = initial.to_vec();
    // Validate the initial state up front so failures surface before simulation.
    net.propensities(&counts, volume)?;
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(StochasticError::Network(NetworkError::NonPhysicalInput(
            "t_end",
        )));
    }

    let mut times = vec![0.0];
    let mut states = vec![counts.clone()];
    let mut time = 0.0_f64;
    let mut absorbing = false;

    loop {
        let propensities = net.propensities(&counts, volume)?;
        let (total, choice) = total_and_choice(&propensities, rng.next_f64());
        let Some(reaction) = choice else {
            absorbing = true;
            break;
        };
        let wait = exponential(rng, total);
        if time + wait >= t_end {
            break;
        }
        time += wait;
        net.apply_event(&mut counts, reaction)?;
        times.push(time);
        states.push(counts.clone());
        if times.len() - 1 > max_events {
            return Err(StochasticError::EventLimit {
                events: times.len() - 1,
                time,
            });
        }
    }

    let end_time = if absorbing { time } else { t_end };
    Ok(SsaTrajectory {
        times,
        counts: states,
        end_time,
        absorbing,
    })
}

/// Fixed-step tau-leap sample path.
///
/// Each step uses the propensities at its start and Poisson-distributed firing
/// counts. If an event would make a population negative, `tau` is halved and
/// the step is redrawn from a restored RNG state, up to 32 times. See the
/// module documentation for the accuracy caveat: this is a first-order
/// approximation in `τ`.
pub fn tau_leap(
    net: &ReactionNetwork,
    initial: &[u64],
    volume: f64,
    t_end: f64,
    tau: f64,
    rng: &mut Rng,
) -> Result<SsaTrajectory, StochasticError> {
    if !(tau.is_finite() && tau > 0.0) {
        return Err(StochasticError::Network(NetworkError::NonPhysicalInput(
            "tau",
        )));
    }
    let mut counts = initial.to_vec();
    net.propensities(&counts, volume)?;
    if !(t_end.is_finite() && t_end > 0.0) {
        return Err(StochasticError::Network(NetworkError::NonPhysicalInput(
            "t_end",
        )));
    }

    let mut times = vec![0.0];
    let mut states = vec![counts.clone()];
    let mut time = 0.0_f64;
    let step = tau;

    while time < t_end {
        let mut dt = step.min(t_end - time);
        if !(dt.is_finite() && dt > 0.0) || time + dt <= time {
            return Err(StochasticError::StepRejected { time, tau: dt });
        }
        let mut accepted = None;
        for _attempt in 0..32 {
            let saved = rng.clone();
            let propensities = net.propensities(&counts, volume)?;
            let mut trial = counts.clone();
            let mut valid = true;
            for (reaction, a) in propensities.iter().enumerate() {
                let firings = poisson(rng, a * dt);
                if firings == 0 {
                    continue;
                }
                let net_change = net.reactions()[reaction].net();
                for &(species, delta) in net_change {
                    if delta < 0 {
                        let consumed = delta.unsigned_abs() * firings;
                        if trial[species] < consumed {
                            valid = false;
                        }
                    }
                }
                if !valid {
                    break;
                }
                for &(species, delta) in net_change {
                    if delta >= 0 {
                        trial[species] += delta as u64 * firings;
                    } else {
                        trial[species] -= delta.unsigned_abs() * firings;
                    }
                }
            }
            if valid {
                accepted = Some((trial, dt));
                break;
            }
            // Redraw with a smaller step from the same RNG state without
            // permanently shrinking the nominal step size.
            *rng = saved;
            dt *= 0.5;
            if !(dt.is_finite() && dt > 0.0) || time + dt <= time {
                break;
            }
        }
        let Some((trial, used_dt)) = accepted else {
            return Err(StochasticError::StepRejected { time, tau: dt });
        };
        counts = trial;
        time += used_dt;
        times.push(time);
        states.push(counts.clone());
    }

    Ok(SsaTrajectory {
        times,
        counts: states,
        end_time: t_end,
        absorbing: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{ReactionNetwork, ReactionSpec, reversible_pair};
    use crate::rate::MassAction;

    const N: u64 = 40;
    const K1: f64 = 0.3;
    const K2: f64 = 0.7;

    #[test]
    fn ssa_reversible_stationary_mean_within_3_se_and_variance_within_10_percent() {
        let net = reversible_pair(K1, K2).unwrap();
        let mut rng = Rng::from_seed(0xC0FFEE);
        let t_end = 2000.0;
        let warmup = 100.0;
        let run = gillespie_direct(&net, &[N, 0], 1.0, t_end, 5_000_000, &mut rng).unwrap();

        // Stationary law of A ⇌ B with conserved total N is Binomial(N, p)
        // with p = k2/(k1+k2): equilibrium means k1[A] = k2[B].
        let p = K2 / (K1 + K2);
        let analytic_mean = N as f64 * p;
        let analytic_var = N as f64 * p * (1.0 - p);
        let mean = run.time_average(0, warmup);
        let var = run.time_variance(0, warmup);
        let tau_corr = 1.0 / (K1 + K2);
        let standard_error = (2.0 * tau_corr * analytic_var / (t_end - warmup)).sqrt();

        assert!(
            (mean - analytic_mean).abs() <= 3.0 * standard_error,
            "stationary mean(A)={mean} analytic={analytic_mean} 3SE={} (events={}, window={})",
            3.0 * standard_error,
            run.events(),
            t_end - warmup
        );
        let rel_var = (var - analytic_var).abs() / analytic_var;
        assert!(
            rel_var <= 0.10,
            "stationary variance(A)={var} analytic={analytic_var} relative error={rel_var}"
        );
        // Total molecule count is conserved exactly along the path.
        assert!(run.counts.iter().all(|c| c[0] + c[1] == N));
    }

    #[test]
    fn ssa_is_bit_reproducible_for_a_seed() {
        let net = reversible_pair(K1, K2).unwrap();
        let run = |seed| {
            let mut rng = Rng::from_seed(seed);
            gillespie_direct(&net, &[N, 0], 1.0, 5.0, 100_000, &mut rng).unwrap()
        };
        let a = run(99);
        let b = run(99);
        let c = run(100);
        assert_eq!(a, b, "same seed must reproduce the path exactly");
        assert_ne!(a.counts, c.counts, "different seeds should diverge");
    }

    #[test]
    fn tau_leap_and_ssa_agree_on_mean_within_5_percent() {
        let (k1, k2) = (0.2, 0.1);
        let net = reversible_pair(k1, k2).unwrap();
        let n = 500_u64;
        let t_end = 10.0;
        let runs = 100;

        let mut ssa_sum = 0.0;
        let mut leak_sum = 0.0;
        for run in 0..runs {
            let mut rng = Rng::from_seed(10_000 + run);
            let ssa = gillespie_direct(&net, &[n, 0], 1.0, t_end, 1_000_000, &mut rng).unwrap();
            ssa_sum += ssa.final_counts()[1] as f64;

            let mut rng = Rng::from_seed(50_000 + run);
            let leak = tau_leap(&net, &[n, 0], 1.0, t_end, 0.02, &mut rng).unwrap();
            leak_sum += leak.final_counts()[1] as f64;
        }
        let ssa_mean = ssa_sum / runs as f64;
        let leak_mean = leak_sum / runs as f64;
        // Analytic mean B(t) = N·k1/(k1+k2)·(1 − e^-(k1+k2)t).
        let analytic = n as f64 * k1 / (k1 + k2) * (1.0 - (-(k1 + k2) * t_end).exp());
        let rel = (leak_mean - ssa_mean).abs() / ssa_mean;
        assert!(
            rel <= 0.05,
            "tau-leap mean B={leak_mean} vs SSA mean={ssa_mean} relative diff={rel} \
             (analytic={analytic}, tau=0.02, runs={runs})"
        );
        assert!(
            (ssa_mean - analytic).abs() / analytic < 0.02,
            "SSA ensemble mean={ssa_mean} analytic={analytic}"
        );
    }

    #[test]
    fn tau_leap_monomerise_is_bounded_and_conserves_total() {
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(1.0)),
        )
        .unwrap();
        let mut rng = Rng::from_seed(3);
        // A step of 5 s with k=1 would overshoot A far below zero; the solver
        // must shrink tau instead of producing negative counts.
        let run = tau_leap(&net, &[10, 0], 1.0, 5.0, 5.0, &mut rng).unwrap();
        assert!(run.counts.iter().all(|c| c[0] + c[1] == 10));
        assert!(run.times.last().copied().unwrap() >= 5.0);
    }

    #[test]
    fn event_limit_is_reported_not_truncated() {
        let net = reversible_pair(1.0, 1.0).unwrap();
        let mut rng = Rng::from_seed(1);
        let result = gillespie_direct(&net, &[10, 10], 1.0, 100.0, 5, &mut rng);
        assert!(matches!(result, Err(StochasticError::EventLimit { .. })));
    }

    #[test]
    fn tau_leap_does_not_permanently_shrink_step() {
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(1.0)),
        )
        .unwrap();
        let mut rng = Rng::from_seed(7);
        // Nominal tau = 1.0 overshoots early, then succeeds again on later steps
        // without staying stuck at a tiny halved step size.
        let run = tau_leap(&net, &[100, 0], 1.0, 10.0, 1.0, &mut rng).unwrap();
        assert!(run.counts.iter().all(|c| c[0] + c[1] == 100));
        assert!(run.times.last().copied().unwrap() >= 10.0);
        let max_used_dt = run
            .times
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .fold(0.0_f64, f64::max);
        assert!(
            max_used_dt > 0.5,
            "step stayed permanently shrunk: max_used_dt={max_used_dt}"
        );
    }
}
