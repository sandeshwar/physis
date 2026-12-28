//! Deterministic integration of a reaction network's ODE `dc/dt = S·r(c)`.
//!
//! Classical fourth-order Runge–Kutta with a step-doubling error estimate:
//! one step of size `h` and two steps of size `h/2` are compared, the two-half
//! solution is Richardson-extrapolated, and
//!
//! ```text
//! error ≈ |c(h/2, twice) − c(h)| / 15
//! ```
//!
//! is reported for every accepted step. A local error estimate of a fourth-order
//! step is `C h⁵`; the two half steps contribute `C h⁵ / 16`, so the difference
//! is `(15/16) C h⁵` and the half-step error is the difference divided by 15.
//!
//! Step size is controller-driven with the usual I-controller exponents 1/5
//! (accepted) and 1/4 (rejected), clamped to `[0.2, 5]` per attempt.

use crate::network::{NetworkError, ReactionNetwork};

/// Adaptive RK4 configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Rk4Config {
    /// Absolute tolerance on each concentration, in `mol/m³`.
    pub abs_tol: f64,
    /// Relative tolerance on each concentration.
    pub rel_tol: f64,
    /// First trial step, seconds.
    pub initial_dt: f64,
    /// Smallest step the controller may take, seconds.
    pub min_dt: f64,
    /// Largest step the controller may take, seconds.
    pub max_dt: f64,
    /// Hard cap on attempts, accepted or rejected.
    pub max_steps: usize,
}

impl Default for Rk4Config {
    fn default() -> Self {
        Self {
            abs_tol: 1e-8,
            rel_tol: 1e-8,
            initial_dt: 1e-3,
            min_dt: 1e-14,
            max_dt: 1.0,
            max_steps: 100_000,
        }
    }
}

impl Rk4Config {
    /// Configuration with the given tolerances and otherwise generous limits.
    #[must_use]
    pub fn with_tolerance(abs_tol: f64, rel_tol: f64) -> Self {
        Self {
            abs_tol,
            rel_tol,
            ..Self::default()
        }
    }

    fn validate(&self) -> Result<(), DeterministicError> {
        if !(self.abs_tol.is_finite()
            && self.abs_tol > 0.0
            && self.rel_tol.is_finite()
            && self.rel_tol >= 0.0)
        {
            return Err(DeterministicError::InvalidConfig(
                "tolerances must be positive",
            ));
        }
        if !(self.initial_dt.is_finite()
            && self.initial_dt > 0.0
            && self.min_dt.is_finite()
            && self.min_dt > 0.0
            && self.max_dt.is_finite()
            && self.max_dt >= self.min_dt)
        {
            return Err(DeterministicError::InvalidConfig(
                "step bounds are inconsistent",
            ));
        }
        Ok(())
    }
}

/// Errors from deterministic integration.
#[derive(Debug, Clone, PartialEq)]
pub enum DeterministicError {
    /// Bad [`Rk4Config`].
    InvalidConfig(&'static str),
    /// The network rejected the state or a derivative evaluation.
    Network(NetworkError),
    /// The controller needed a step below `min_dt`.
    StepUnderflow {
        /// Time reached before the failure.
        time: f64,
        /// Step that was requested.
        dt: f64,
    },
    /// `max_steps` was exhausted.
    StepLimit {
        /// Time reached before the failure.
        time: f64,
    },
}

impl std::fmt::Display for DeterministicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(why) => write!(f, "invalid integrator configuration: {why}"),
            Self::Network(err) => write!(f, "network evaluation failed: {err}"),
            Self::StepUnderflow { time, dt } => {
                write!(f, "step {dt:e} under min_dt at t={time}")
            }
            Self::StepLimit { time } => write!(f, "step limit reached at t={time}"),
        }
    }
}

impl std::error::Error for DeterministicError {}

impl From<NetworkError> for DeterministicError {
    fn from(err: NetworkError) -> Self {
        Self::Network(err)
    }
}

/// One accepted or rejected step, including its error estimate.
#[derive(Debug, Clone, PartialEq)]
pub struct StepReport {
    /// Time at the start of the step.
    pub time: f64,
    /// Step size attempted, seconds.
    pub dt: f64,
    /// Whether the controller accepted the step.
    pub accepted: bool,
    /// Extrapolated state after the step (same as the pre-step state if rejected).
    pub state: Vec<f64>,
    /// Per-species error estimate `|c_half − c_full| / 15`, in `mol/m³`.
    pub error: Vec<f64>,
}

impl StepReport {
    /// Largest per-species error estimate of this step.
    #[must_use]
    pub fn max_error(&self) -> f64 {
        self.error.iter().fold(0.0_f64, |acc, e| acc.max(*e))
    }
}

/// A solved trajectory.
#[derive(Debug, Clone, PartialEq)]
pub struct Trajectory {
    /// Sample times, starting at the initial time.
    pub times: Vec<f64>,
    /// Concentration vectors; `states[k]` is at `times[k]`.
    pub states: Vec<Vec<f64>>,
    /// Every step attempt, accepted or not, with its error estimate.
    pub steps: Vec<StepReport>,
}

impl Trajectory {
    /// Final time.
    #[must_use]
    pub fn end_time(&self) -> f64 {
        self.times.last().copied().unwrap_or(0.0)
    }

    /// Final concentration vector.
    #[must_use]
    pub fn final_state(&self) -> &[f64] {
        self.states.last().map_or(&[], Vec::as_slice)
    }

    /// Largest error estimate over all accepted steps.
    #[must_use]
    pub fn max_accepted_error(&self) -> f64 {
        self.steps
            .iter()
            .filter(|step| step.accepted)
            .fold(0.0_f64, |acc, step| acc.max(step.max_error()))
    }

    /// Number of rejected steps.
    #[must_use]
    pub fn rejected_steps(&self) -> usize {
        self.steps.iter().filter(|step| !step.accepted).count()
    }
}

fn rk4_step(
    state: &[f64],
    dt: f64,
    derivative: impl Fn(&[f64]) -> Result<Vec<f64>, NetworkError>,
) -> Result<Vec<f64>, NetworkError> {
    let n = state.len();
    let k1 = derivative(state)?;
    let stage = |base: &[f64], k: &[f64], factor: f64| -> Vec<f64> {
        (0..n).map(|i| base[i] + factor * dt * k[i]).collect()
    };
    let k2 = derivative(&stage(state, &k1, 0.5))?;
    let k3 = derivative(&stage(state, &k2, 0.5))?;
    let k4 = derivative(&stage(state, &k3, 1.0))?;
    Ok((0..n)
        .map(|i| state[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]))
        .collect())
}

/// One RK4 step of size `dt`, without error control.
pub fn rk4_step_plain(
    net: &ReactionNetwork,
    state: &[f64],
    dt: f64,
) -> Result<Vec<f64>, DeterministicError> {
    net.check_state(state)?;
    let next = rk4_step(state, dt, |s| net.derivatives(s))?;
    net.check_state(&next)?;
    Ok(next)
}

/// One step with the step-doubling estimate and Richardson extrapolation.
pub fn step_doubling(
    net: &ReactionNetwork,
    time: f64,
    state: &[f64],
    dt: f64,
) -> Result<StepReport, DeterministicError> {
    net.check_state(state)?;
    let derivative = |s: &[f64]| net.derivatives(s);
    let full = rk4_step(state, dt, derivative)?;
    let half = rk4_step(state, dt / 2.0, derivative)?;
    let half = rk4_step(&half, dt / 2.0, derivative)?;
    let mut extrapolated = Vec::with_capacity(state.len());
    let mut error = Vec::with_capacity(state.len());
    for (fine, coarse) in half.iter().zip(&full) {
        let correction = (fine - coarse) / 15.0;
        extrapolated.push(fine + correction);
        error.push(correction.abs());
    }
    Ok(StepReport {
        time,
        dt,
        accepted: true,
        state: extrapolated,
        error,
    })
}

fn error_norm(state: &[f64], error: &[f64], cfg: &Rk4Config) -> f64 {
    state
        .iter()
        .zip(error)
        .map(|(c, e)| e / (cfg.abs_tol + cfg.rel_tol * c.abs()))
        .fold(0.0_f64, f64::max)
}

/// Integrates from `initial` to `t_end`, adapting the step to the tolerances.
pub fn integrate(
    net: &ReactionNetwork,
    initial: &[f64],
    t_end: f64,
    cfg: &Rk4Config,
) -> Result<Trajectory, DeterministicError> {
    cfg.validate()?;
    net.check_state(initial)?;
    if !(t_end.is_finite() && t_end >= 0.0) {
        return Err(DeterministicError::InvalidConfig(
            "t_end must be finite and non-negative",
        ));
    }

    let mut trajectory = Trajectory {
        times: vec![0.0],
        states: vec![initial.to_vec()],
        steps: Vec::new(),
    };
    let mut time = 0.0_f64;
    let mut state = initial.to_vec();
    let mut dt = cfg.initial_dt.min(cfg.max_dt);
    let mut attempts = 0_usize;

    while time < t_end {
        if attempts >= cfg.max_steps {
            return Err(DeterministicError::StepLimit { time });
        }
        attempts += 1;
        dt = dt.min(t_end - time).min(cfg.max_dt);

        let report = match step_doubling(net, time, &state, dt) {
            Ok(report) => report,
            Err(DeterministicError::Network(NetworkError::NonPhysicalInput(_))) => {
                trajectory.steps.push(StepReport {
                    time,
                    dt,
                    accepted: false,
                    state: state.clone(),
                    error: vec![f64::INFINITY; state.len()],
                });
                if dt <= cfg.min_dt {
                    return Err(DeterministicError::StepUnderflow { time, dt });
                }
                dt = (dt * 0.5).max(cfg.min_dt);
                continue;
            }
            Err(err) => return Err(err),
        };
        let state_valid = net.check_state(&report.state).is_ok();
        let error_valid = report.error.iter().all(|e| e.is_finite());
        let norm = if state_valid && error_valid {
            error_norm(&state, &report.error, cfg)
        } else {
            f64::INFINITY
        };
        let mut report = report;
        if norm.is_finite() && norm <= 1.0 {
            let growth = if norm > 0.0 {
                (0.9 * norm.powf(-0.2)).clamp(0.2, 5.0)
            } else {
                5.0
            };
            time += dt;
            state = report.state.clone();
            trajectory.times.push(time);
            trajectory.states.push(state.clone());
            trajectory.steps.push(report);
            dt *= growth;
        } else {
            report.accepted = false;
            report.state = state.clone();
            trajectory.steps.push(report);
            if dt <= cfg.min_dt {
                return Err(DeterministicError::StepUnderflow { time, dt });
            }
            let shrink = if norm.is_finite() {
                (0.9 * norm.powf(-0.25)).clamp(0.2, 1.0)
            } else {
                0.5
            };
            dt = (dt * shrink).max(cfg.min_dt);
        }
    }
    Ok(trajectory)
}

/// Fixed-step RK4, `steps` steps of size `dt`.
///
/// Used to check the convergence order; adaptive integration is the default.
pub fn integrate_fixed(
    net: &ReactionNetwork,
    initial: &[f64],
    dt: f64,
    steps: usize,
) -> Result<Trajectory, DeterministicError> {
    net.check_state(initial)?;
    if !(dt.is_finite() && dt > 0.0) {
        return Err(DeterministicError::InvalidConfig("dt must be positive"));
    }
    let mut trajectory = Trajectory {
        times: vec![0.0],
        states: vec![initial.to_vec()],
        steps: Vec::with_capacity(steps),
    };
    let mut time = 0.0;
    let mut state = initial.to_vec();
    for _ in 0..steps {
        state = rk4_step_plain(net, &state, dt)?;
        time += dt;
        trajectory.times.push(time);
        trajectory.states.push(state.clone());
        trajectory.steps.push(StepReport {
            time,
            dt,
            accepted: true,
            state: state.clone(),
            error: vec![0.0; state.len()],
        });
    }
    Ok(trajectory)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::{ReactionNetwork, ReactionSpec, reversible_pair};
    use crate::rate::MassAction;

    fn decay(k: f64) -> ReactionNetwork {
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("decay", [("A", 1.0)], [("B", 1.0)]).with_law(MassAction::new(k)),
        )
        .unwrap();
        net
    }

    #[test]
    fn first_order_decay_matches_exp_inside_1e_6_relative() {
        let k = 0.7;
        let t_end = 2.0;
        let net = decay(k);
        let cfg = Rk4Config::with_tolerance(1e-12, 1e-12);
        let trajectory = integrate(&net, &[1.0, 0.0], t_end, &cfg).unwrap();
        let a = trajectory.final_state()[0];
        let analytic = (-k * t_end).exp();
        let rel = (a - analytic).abs() / analytic;
        assert!(
            rel < 1e-6,
            "A(2.0)={a} analytic={analytic} relative error={rel:e} (measured, inside 1e-6)"
        );
        assert!(trajectory.max_accepted_error() <= 1e-12 + 1e-12 * analytic);
        assert!(trajectory.steps.iter().all(|s| s.error.len() == 2));
    }

    #[test]
    fn reversible_system_reaches_k1_over_k2_inside_1e_3() {
        let (k1, k2) = (2.0, 0.5);
        let net = reversible_pair(k1, k2).unwrap();
        let cfg = Rk4Config::with_tolerance(1e-12, 1e-12);
        let trajectory = integrate(&net, &[1.0, 0.0], 50.0, &cfg).unwrap();
        let [a, b] = [trajectory.final_state()[0], trajectory.final_state()[1]];
        let ratio = b / a;
        let analytic = k1 / k2;
        let rel = (ratio - analytic).abs() / analytic;
        assert!(
            rel < 1e-3,
            "B/A={ratio} k1/k2={analytic} relative error={rel:e} (measured, inside 1e-3)"
        );
        // The equilibrium fractions are k2/(k1+k2) and k1/(k1+k2).
        assert!((a - k2 / (k1 + k2)).abs() < 1e-6);
        assert!((a + b - 1.0).abs() < 1e-12);
    }

    #[test]
    fn two_reaction_reversible_network_conserves_elements_and_reaches_equilibrium() {
        use crate::elements::{Formula, element_totals, relative_drift};
        use crate::network::ReactionSpec;

        // 2 A ⇌ B with A = C and B = C2: two reactions, a product species, and
        // a balance that is per element (carbon) rather than per molecule.
        let (k1, k2) = (0.8, 0.3);
        let mut net = ReactionNetwork::new(["A", "B"]).unwrap();
        net.add_reaction(
            ReactionSpec::new("dimerise", [("A", 2.0)], [("B", 1.0)]).with_law(MassAction::new(k1)),
        )
        .unwrap();
        net.add_reaction(
            ReactionSpec::new("dissociate", [("B", 1.0)], [("A", 2.0)])
                .with_law(MassAction::new(k2)),
        )
        .unwrap();

        let formulas = [Formula::parse("C").unwrap(), Formula::parse("C2").unwrap()];
        let initial = [2.0, 0.0];
        let cfg = Rk4Config::with_tolerance(1e-12, 1e-12);
        let trajectory = integrate(&net, &initial, 40.0, &cfg).unwrap();
        let final_state = trajectory.final_state();
        let before = element_totals(&formulas, &initial);
        let after = element_totals(&formulas, final_state);
        let drift = relative_drift(&before, &after);
        assert!(
            drift["C"] < 1e-12,
            "carbon relative drift {} exceeds 1e-12",
            drift["C"]
        );

        // 2 k1 A² = k2 B and A + 2 B = 2, so the positive root is analytic.
        let [a, b] = [final_state[0], final_state[1]];
        let analytic_a = (-k2 + (k2 * k2 + 16.0 * k1 * k2).sqrt()) / (4.0 * k1);
        let analytic_b = (2.0 - analytic_a) / 2.0;
        let rel_a = (a - analytic_a).abs() / analytic_a;
        let rel_b = (b - analytic_b).abs() / analytic_b;
        assert!(
            rel_a < 1e-3 && rel_b < 1e-3,
            "A={a} analytic={analytic_a} (rel {rel_a:e}); B={b} analytic={analytic_b} (rel {rel_b:e})"
        );
    }

    #[test]
    fn blueprint_respiration_tracks_products_and_conserves_elements() {
        use crate::elements::{Formula, element_totals, relative_drift};
        use crate::network::aerobic_respiration;

        let net = aerobic_respiration().unwrap();
        let initial = [1.0, 60.0, 0.0, 0.0, 0.0];
        let cfg = Rk4Config::with_tolerance(1e-12, 1e-12);
        let trajectory = integrate(&net, &initial, 0.1, &cfg).unwrap();
        let final_state = trajectory.final_state();
        assert!(final_state[2] > 0.0, "CO2 must be produced");
        assert!(final_state[3] > 0.0, "H2O must be produced");
        assert!(final_state[4] > 0.0, "ATP must be produced");
        let formulas = [
            Formula::parse("C6H12O6").unwrap(),
            Formula::parse("O2").unwrap(),
            Formula::parse("CO2").unwrap(),
            Formula::parse("H2O").unwrap(),
            Formula::default(),
        ];
        let before = element_totals(&formulas, &initial);
        let after = element_totals(&formulas, final_state);
        let drift = relative_drift(&before, &after);
        for element in ["C", "H", "O"] {
            assert!(
                drift[element] < 1e-12,
                "{element} relative drift {} exceeds 1e-12",
                drift[element]
            );
        }
    }

    #[test]
    fn rk4_converges_with_fourth_order() {
        let net = decay(1.0);
        let t_end = 1.0_f64;
        let analytic = (-t_end).exp();
        let coarse = integrate_fixed(&net, &[1.0, 0.0], t_end / 10.0, 10).unwrap();
        let fine = integrate_fixed(&net, &[1.0, 0.0], t_end / 20.0, 20).unwrap();
        let coarse_err = (coarse.final_state()[0] - analytic).abs();
        let fine_err = (fine.final_state()[0] - analytic).abs();
        let ratio = coarse_err / fine_err;
        assert!(
            (15.5..=17.5).contains(&ratio),
            "error ratio on halving dt = {ratio} (RK4 predicts 16)"
        );
    }

    #[test]
    fn error_estimate_tracks_truncation_error() {
        let net = decay(1.0);
        let report = step_doubling(&net, 0.0, &[1.0, 0.0], 0.1).unwrap();
        // Local truncation error of RK4 reduces cleanly under halving.
        let coarser = step_doubling(&net, 0.0, &[1.0, 0.0], 0.2).unwrap();
        let ratio = coarser.max_error() / report.max_error();
        assert!(ratio > 4.0 && ratio < 64.0, "error ratio = {ratio}");
        assert!(report.max_error() > 0.0);
    }

    #[test]
    fn rejects_consumed_population() {
        let net = decay(1.0);
        assert!(matches!(
            integrate(&net, &[1.0], 1.0, &Rk4Config::default()),
            Err(DeterministicError::Network(
                NetworkError::VectorLength { .. }
            ))
        ));
    }

    #[test]
    fn shrinks_step_on_negative_intermediate_stage_and_fixed_step_errors() {
        let net = decay(10.0);
        // With k = 10 and dt = 0.5, intermediate RK4 stages go negative.
        assert!(matches!(
            rk4_step_plain(&net, &[1.0, 0.0], 0.5),
            Err(DeterministicError::Network(NetworkError::NonPhysicalInput(
                "concentrations"
            )))
        ));
        assert!(matches!(
            integrate_fixed(&net, &[1.0, 0.0], 0.5, 1),
            Err(DeterministicError::Network(NetworkError::NonPhysicalInput(
                "concentrations"
            )))
        ));

        let cfg = Rk4Config {
            initial_dt: 0.5,
            min_dt: 1e-12,
            max_dt: 0.5,
            ..Rk4Config::with_tolerance(1e-8, 1e-8)
        };
        let trajectory = integrate(&net, &[1.0, 0.0], 1.0, &cfg).unwrap();
        assert!(trajectory.rejected_steps() >= 1);
        let analytic = (-10.0_f64).exp();
        assert!((trajectory.final_state()[0] - analytic).abs() < 1e-6);
    }
}
