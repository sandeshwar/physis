//! Simple population dynamics: Lotka-Volterra predator-prey cycles and
//! logistic growth, integrated with classic RK4.
//!
//! Lotka-Volterra: dx/dt = alpha x - beta x y (prey),
//! dy/dt = delta x y - gamma y (predator). The coexistence equilibrium is
//! (x*, y*) = (gamma/delta, alpha/beta); near it the period linearises to
//! 2 pi / sqrt(alpha gamma), while far from it the (conservative) cycle
//! period depends on amplitude. Logistic growth: dx/dt = r x (1 - x/K).
//! Standard library only; caller supplies finite parameters (K != 0).

/// Lotka-Volterra parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LotkaVolterraParams {
    /// Prey growth rate alpha.
    pub alpha: f64,
    /// Predation rate beta (per predator).
    pub beta: f64,
    /// Predator growth per prey eaten, delta.
    pub delta: f64,
    /// Predator mortality gamma.
    pub gamma: f64,
}

/// Right-hand side [dx/dt, dy/dt] of the Lotka-Volterra system at state.
pub fn lotka_volterra_rhs(state: [f64; 2], params: &LotkaVolterraParams) -> [f64; 2] {
    let [x, y] = state;
    [
        params.alpha * x - params.beta * x * y,
        params.delta * x * y - params.gamma * y,
    ]
}

/// One classic RK4 step of Lotka-Volterra from state [prey, predator].
pub fn lotka_volterra_step(state: [f64; 2], dt: f64, params: &LotkaVolterraParams) -> [f64; 2] {
    let k1 = lotka_volterra_rhs(state, params);
    let s2 = [state[0] + 0.5 * dt * k1[0], state[1] + 0.5 * dt * k1[1]];
    let k2 = lotka_volterra_rhs(s2, params);
    let s3 = [state[0] + 0.5 * dt * k2[0], state[1] + 0.5 * dt * k2[1]];
    let k3 = lotka_volterra_rhs(s3, params);
    let s4 = [state[0] + dt * k3[0], state[1] + dt * k3[1]];
    let k4 = lotka_volterra_rhs(s4, params);
    [
        state[0] + dt / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
        state[1] + dt / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]),
    ]
}

/// Simulate Lotka-Volterra for steps RK4 steps of size dt from (x0, y0).
///
/// The returned trajectory includes the initial state, so it has
/// steps + 1 entries: traj[0] = [x0, y0], traj[i + 1] is one step after traj[i].
#[allow(clippy::too_many_arguments)] // flat parameter list per spec
pub fn simulate_lotka_volterra(
    x0: f64,
    y0: f64,
    alpha: f64,
    beta: f64,
    delta: f64,
    gamma: f64,
    dt: f64,
    steps: usize,
) -> Vec<[f64; 2]> {
    let params = LotkaVolterraParams {
        alpha,
        beta,
        delta,
        gamma,
    };
    let mut traj = Vec::with_capacity(steps + 1);
    let mut state = [x0, y0];
    traj.push(state);
    for _ in 0..steps {
        state = lotka_volterra_step(state, dt, &params);
        traj.push(state);
    }
    traj
}

/// Logistic right-hand side: r x (1 - x/K). Requires K != 0.
pub fn logistic_rhs(r: f64, k: f64, x: f64) -> f64 {
    r * x * (1.0 - x / k)
}

/// Simulate logistic growth x' = r x (1 - x/K) by RK4 for steps steps of
/// size dt from x0. The trajectory includes x0, so it has steps + 1 entries.
pub fn simulate_logistic(r: f64, k: f64, x0: f64, dt: f64, steps: usize) -> Vec<f64> {
    let mut traj = Vec::with_capacity(steps + 1);
    let mut x = x0;
    traj.push(x);
    for _ in 0..steps {
        let k1 = logistic_rhs(r, k, x);
        let k2 = logistic_rhs(r, k, x + 0.5 * dt * k1);
        let k3 = logistic_rhs(r, k, x + 0.5 * dt * k2);
        let k4 = logistic_rhs(r, k, x + dt * k3);
        x += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        traj.push(x);
    }
    traj
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equilibrium_is_fixed_point() {
        let (alpha, beta, delta, gamma): (f64, f64, f64, f64) = (1.2, 0.3, 0.2, 0.9);
        let x_star = gamma / delta;
        let y_star = alpha / beta;
        assert!((x_star - 4.5).abs() < 1e-15 && (y_star - 4.0).abs() < 1e-15);
        let params = LotkaVolterraParams {
            alpha,
            beta,
            delta,
            gamma,
        };
        let rhs = lotka_volterra_rhs([x_star, y_star], &params);
        assert!(
            rhs[0].abs() < 1e-12 && rhs[1].abs() < 1e-12,
            "rhs at equilibrium {rhs:?}"
        );
        let traj = simulate_lotka_volterra(x_star, y_star, alpha, beta, delta, gamma, 0.05, 200);
        for s in &traj {
            assert!(
                (s[0] - x_star).abs() < 1e-9 && (s[1] - y_star).abs() < 1e-9,
                "drifted to {s:?}"
            );
        }
    }

    #[test]
    fn oscillation_period_near_linearised_value() {
        let (alpha, beta, delta, gamma) = (1.0, 0.1, 0.1, 1.0);
        let x_star = gamma / delta; // 10
        let y_star = alpha / beta; // 10
        let dt = 0.01;
        let steps = 4000usize;
        let traj =
            simulate_lotka_volterra(x_star * 1.05, y_star, alpha, beta, delta, gamma, dt, steps);
        assert_eq!(traj.len(), steps + 1);
        // Populations stay positive and bounded on the cycle.
        for s in &traj {
            assert!(s[0] > 0.0 && s[1] > 0.0, "non-positive population {s:?}");
            assert!(s[0] < 30.0 && s[1] < 30.0, "unbounded population {s:?}");
        }
        // Upward zero crossings of (prey - x*) give the period.
        let mut crossings: Vec<f64> = Vec::new();
        for i in 1..traj.len() {
            let a = traj[i - 1][0] - x_star;
            let b = traj[i][0] - x_star;
            if a < 0.0 && b >= 0.0 {
                let frac = -a / (b - a);
                crossings.push((i - 1) as f64 * dt + frac * dt);
            }
        }
        assert!(
            crossings.len() >= 3,
            "only {} upward crossings",
            crossings.len()
        );
        let periods: Vec<f64> = crossings.windows(2).map(|w| w[1] - w[0]).collect();
        let measured = periods.iter().sum::<f64>() / periods.len() as f64;
        let linearised = 2.0 * std::f64::consts::PI / (alpha * gamma).sqrt();
        eprintln!("measured LV period = {measured:.4} (linearised {linearised:.4})");
        assert!(
            (measured - linearised).abs() / linearised < 0.20,
            "period {measured} vs linearised {linearised}"
        );
    }

    #[test]
    fn larger_cycle_still_oscillates() {
        // A bigger excursion leaves the linearised regime but must remain
        // a bounded positive oscillation (RK4 must not blow up).
        let traj = simulate_lotka_volterra(20.0, 5.0, 1.0, 0.1, 0.1, 1.0, 0.005, 4000);
        let mut prey_min = f64::INFINITY;
        let mut prey_max = 0.0f64;
        for s in &traj {
            assert!(s[0] > 0.0 && s[1] > 0.0 && s[0].is_finite() && s[1].is_finite());
            prey_min = prey_min.min(s[0]);
            prey_max = prey_max.max(s[0]);
        }
        assert!(
            prey_max > 15.0 && prey_min < 9.0,
            "prey range [{prey_min}, {prey_max}]"
        );
    }

    #[test]
    fn logistic_approaches_carrying_capacity_from_below() {
        let traj = simulate_logistic(0.5, 100.0, 1.0, 0.05, 800); // t = 40
        assert_eq!(traj.len(), 801);
        for w in traj.windows(2) {
            assert!(w[1] > w[0], "not increasing: {} -> {}", w[0], w[1]);
        }
        let last = *traj.last().unwrap();
        assert!((last - 100.0).abs() < 1e-3, "final {last}");
        // Analytic solution at t=40: K / (1 + ((K-x0)/x0) e^{-rt}).
        let analytic: f64 = 100.0 / (1.0 + 99.0 * (-20.0f64).exp());
        assert!(
            (last - analytic).abs() < 1e-6,
            "final {last} vs analytic {analytic}"
        );
    }

    #[test]
    fn logistic_approaches_carrying_capacity_from_above() {
        let traj = simulate_logistic(0.5, 100.0, 200.0, 0.05, 600);
        for w in traj.windows(2) {
            assert!(w[1] < w[0], "not decreasing: {} -> {}", w[0], w[1]);
        }
        let last = *traj.last().unwrap();
        assert!((last - 100.0).abs() < 1e-3, "final {last}");
        let analytic: f64 = 100.0 / (1.0 + ((100.0 - 200.0) / 200.0) * (-15.0f64).exp());
        assert!(
            (last - analytic).abs() < 1e-6,
            "final {last} vs analytic {analytic}"
        );
    }

    #[test]
    fn logistic_rhs_values() {
        assert_eq!(logistic_rhs(0.5, 100.0, 0.0), 0.0);
        assert!((logistic_rhs(0.5, 100.0, 100.0)).abs() < 1e-15);
        assert!((logistic_rhs(0.5, 100.0, 50.0) - 12.5).abs() < 1e-12);
    }
}
