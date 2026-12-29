//! Ito stochastic differential equation (SDE) stepping.
//!
//! Systems of the form dx = f(t, x) dt + g(t, x) dW, where the state x
//! has dimension n and g is an n by n diffusion matrix acting on n
//! independent Wiener increments. Drift f returns a vector of length n.
//! Diffusion g returns a flattened n*n matrix in row-major order:
//! entry (i, j) is at index i*n + j and multiplies the j-th Wiener
//! increment in the i-th state equation.
//!
//! Randomness comes from the shared deterministic generator
//! 'physis_core::SimpleRng', the identical type re-exported as
//! 'physis_runtime::SimpleRng'. (It lives in 'physis-core' because
//! 'physis-runtime' depends on this crate, so this crate cannot depend
//! back on 'physis-runtime' without a Cargo cycle.) Gaussian increments
//! are produced by a Box-Muller transform of 'SimpleRng::next_f64'
//! values, so a fixed seed reproduces a path bit-for-bit.
//!
//! Two stepping methods are provided:
//!
//! - Euler-Maruyama, which supports a full (non-diagonal) diffusion
//!   matrix g.
//! - Milstein, restricted to diagonal diffusion: g must be diagonal
//!   (off-diagonal entries are validated to be approximately zero), so
//!   each state component is driven by its own Wiener process. The
//!   Milstein correction for component i is
//!   0.5 * g_ii(x) * (dg_ii/dx_i) * ((dW_i)^2 - dt), where 'dg' returns a
//!   flattened n*n row-major array whose entry (i, k) is the partial
//!   derivative of the i-th diagonal diffusion coefficient g_ii with
//!   respect to x_k; the correction uses the (i, i) entry. Cross
//!   derivatives (i, k) with k != i do not enter the diagonal-noise
//!   Milstein scheme and are ignored beyond a finiteness check.
//!
//! On any error the state 'x' passed to a step function is left
//! unchanged (the update is computed into a candidate first). Random
//! numbers may already have been drawn when a failure is detected only
//! after drawing (a non-finite candidate); dimension, diagonal and
//! non-finite input validation all happen before drawing.

use std::error::Error;
use std::fmt;

use physis_core::SimpleRng;

/// Errors returned by the stochastic steppers and simulators.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StochasticError {
    /// A returned drift, diffusion or derivative had the wrong length
    /// for the state dimension, the state was empty, or 'dt' was not
    /// positive. The message describes the mismatch.
    DimensionMismatch(String),
    /// The time, step size, state, or a value produced during the step
    /// was NaN or infinite.
    NonFiniteState,
    /// A Milstein step was requested with a non-diagonal diffusion
    /// matrix. Use Euler-Maruyama for full diffusion matrices.
    NonDiagonalDiffusion,
}

impl fmt::Display for StochasticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch(message) => write!(f, "dimension mismatch: {message}"),
            Self::NonFiniteState => f.write_str("non-finite state"),
            Self::NonDiagonalDiffusion => {
                f.write_str("Milstein step requires a diagonal diffusion matrix")
            }
        }
    }
}

impl Error for StochasticError {}

/// Which stochastic integrator 'simulate_stochastic' should use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StochasticMethod {
    /// Euler-Maruyama; supports full diffusion matrices.
    EulerMaruyama,
    /// Milstein; diagonal diffusion only, requires the derivative 'dg'.
    Milstein,
}

/// Relative tolerance for the off-diagonal entries of a diffusion matrix
/// in a Milstein step: entry (i, j), i != j, must satisfy
/// |g_ij| <= tol * (1 + max_k |g_kk|).
const DIAGONAL_TOL: f64 = 1e-10;

/// Validates the shared step/simulate inputs and returns the dimension.
fn validate_inputs(t: f64, x: &[f64], dt: f64) -> Result<usize, StochasticError> {
    if x.is_empty() {
        return Err(StochasticError::DimensionMismatch(
            "state must be non-empty".to_owned(),
        ));
    }
    if !t.is_finite() || !dt.is_finite() || x.iter().any(|value| !value.is_finite()) {
        return Err(StochasticError::NonFiniteState);
    }
    if dt <= 0.0 {
        return Err(StochasticError::DimensionMismatch(format!(
            "dt must be positive, got {dt}"
        )));
    }
    Ok(x.len())
}

/// Checks a closure result for finiteness.
fn check_finite(values: &[f64]) -> Result<(), StochasticError> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(StochasticError::NonFiniteState);
    }
    Ok(())
}

/// Checks that a flattened matrix result has length n*n and is finite.
fn check_matrix(values: &[f64], n: usize, name: &str) -> Result<(), StochasticError> {
    if values.len() != n * n {
        return Err(StochasticError::DimensionMismatch(format!(
            "{name} returned {} values for state dimension {n}; expected {}",
            values.len(),
            n * n
        )));
    }
    check_finite(values)
}

/// One standard normal sample by Box-Muller from the uniform stream.
/// The sine component is discarded; each sample consumes two uniforms.
/// u = 1 - next_f64() lies in (0, 1], and the redraw guard covers the
/// u == 0 corner defensively so log(u) is always finite.
fn gaussian(rng: &mut SimpleRng) -> f64 {
    let mut u1 = 1.0 - rng.next_f64();
    while u1 == 0.0 {
        u1 = 1.0 - rng.next_f64();
    }
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Draws n Wiener increments for a step of length dt: sqrt(dt) * z_i.
fn wiener_increments(n: usize, dt: f64, rng: &mut SimpleRng) -> Vec<f64> {
    let scale = dt.sqrt();
    (0..n).map(|_| scale * gaussian(rng)).collect()
}

/// Advances 'x' by one Euler-Maruyama step of the Ito SDE
/// dx = f(t, x) dt + g(t, x) dW:
///
/// x_i <- x_i + f_i(t, x) dt + sum_j g_ij(t, x) dW_j
///
/// 'g' returns the flattened n*n diffusion matrix in row-major order
/// and may be fully non-diagonal. On error 'x' is unchanged.
///
/// # Errors
///
/// * 'StochasticError::DimensionMismatch' if 'f' does not return n
///   values, 'g' does not return n*n values, the state is empty, or
///   'dt' is not positive.
/// * 'StochasticError::NonFiniteState' if any input or produced value
///   is NaN or infinite.
pub fn euler_maruyama_step<F, G>(
    f: &F,
    g: &G,
    t: f64,
    x: &mut Vec<f64>,
    dt: f64,
    rng: &mut SimpleRng,
) -> Result<(), StochasticError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
    G: Fn(f64, &[f64]) -> Vec<f64>,
{
    let n = validate_inputs(t, x, dt)?;
    let drift = f(t, x);
    if drift.len() != n {
        return Err(StochasticError::DimensionMismatch(format!(
            "drift f returned {} components for state dimension {n}",
            drift.len()
        )));
    }
    check_finite(&drift)?;
    let diffusion = g(t, x);
    check_matrix(&diffusion, n, "diffusion g")?;

    let dw = wiener_increments(n, dt, rng);
    let mut candidate = vec![0.0; n];
    for i in 0..n {
        let mut update = drift[i] * dt;
        for j in 0..n {
            update += diffusion[i * n + j] * dw[j];
        }
        candidate[i] = x[i] + update;
    }
    if candidate.iter().any(|value| !value.is_finite()) {
        return Err(StochasticError::NonFiniteState);
    }
    *x = candidate;
    Ok(())
}

/// Advances 'x' by one Milstein step of the Ito SDE
/// dx = f(t, x) dt + g(t, x) dW, for diagonal diffusion only:
///
/// x_i <- x_i + f_i dt + g_ii dW_i
///        + 0.5 * g_ii * (dg_ii/dx_i) * ((dW_i)^2 - dt)
///
/// 'g' returns the flattened n*n diffusion matrix in row-major order
/// and must be diagonal within tolerance (see module docs); a
/// non-diagonal 'g' yields 'StochasticError::NonDiagonalDiffusion'
/// (use 'euler_maruyama_step' instead). 'dg' returns a flattened n*n
/// row-major array whose entry (i, k) is the partial derivative of
/// g_ii with respect to x_k; only the (i, i) entries are used. On
/// error 'x' is unchanged.
///
/// # Errors
///
/// * 'StochasticError::DimensionMismatch' if 'f' does not return n
///   values, 'g' or 'dg' does not return n*n values, the state is
///   empty, or 'dt' is not positive.
/// * 'StochasticError::NonFiniteState' if any input or produced value
///   is NaN or infinite.
/// * 'StochasticError::NonDiagonalDiffusion' if 'g' has a materially
///   non-zero off-diagonal entry.
pub fn milstein_step<F, G, H>(
    f: &F,
    g: &G,
    dg: &H,
    t: f64,
    x: &mut Vec<f64>,
    dt: f64,
    rng: &mut SimpleRng,
) -> Result<(), StochasticError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
    G: Fn(f64, &[f64]) -> Vec<f64>,
    H: Fn(f64, &[f64]) -> Vec<f64> + ?Sized,
{
    let n = validate_inputs(t, x, dt)?;
    let drift = f(t, x);
    if drift.len() != n {
        return Err(StochasticError::DimensionMismatch(format!(
            "drift f returned {} components for state dimension {n}",
            drift.len()
        )));
    }
    check_finite(&drift)?;
    let diffusion = g(t, x);
    check_matrix(&diffusion, n, "diffusion g")?;
    let derivative = dg(t, x);
    check_matrix(&derivative, n, "diffusion derivative dg")?;

    let diagonal_scale = (0..n)
        .map(|i| diffusion[i * n + i].abs())
        .fold(0.0_f64, f64::max);
    let tolerance = DIAGONAL_TOL * (1.0 + diagonal_scale);
    for i in 0..n {
        for j in 0..n {
            if i != j && diffusion[i * n + j].abs() > tolerance {
                return Err(StochasticError::NonDiagonalDiffusion);
            }
        }
    }

    let dw = wiener_increments(n, dt, rng);
    let mut candidate = vec![0.0; n];
    for i in 0..n {
        let g_ii = diffusion[i * n + i];
        let dg_ii_dx_i = derivative[i * n + i];
        candidate[i] =
            x[i] + drift[i] * dt + g_ii * dw[i] + 0.5 * g_ii * dg_ii_dx_i * (dw[i] * dw[i] - dt);
    }
    if candidate.iter().any(|value| !value.is_finite()) {
        return Err(StochasticError::NonFiniteState);
    }
    *x = candidate;
    Ok(())
}

/// Simulates a full Euler-Maruyama path from 'x0' at 't0' with fixed
/// step 'dt' for 'steps' steps, drawing from 'SimpleRng::new(seed)'.
/// The returned path has 'steps + 1' entries and includes 'x0' first,
/// so the same seed reproduces the identical path.
///
/// # Errors
///
/// Propagates the errors of 'euler_maruyama_step'; on error no partial
/// path is returned.
pub fn simulate_euler_maruyama<F, G>(
    f: &F,
    g: &G,
    x0: &[f64],
    t0: f64,
    dt: f64,
    steps: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, StochasticError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
    G: Fn(f64, &[f64]) -> Vec<f64>,
{
    validate_inputs(t0, x0, dt)?;
    let mut rng = SimpleRng::new(seed);
    let mut state = x0.to_vec();
    let mut path = Vec::with_capacity(steps + 1);
    path.push(state.clone());
    for step in 0..steps {
        let t = t0 + step as f64 * dt;
        euler_maruyama_step(f, g, t, &mut state, dt, &mut rng)?;
        path.push(state.clone());
    }
    Ok(path)
}

/// Simulates a full Milstein path (diagonal diffusion only) from 'x0'
/// at 't0' with fixed step 'dt' for 'steps' steps, drawing from
/// 'SimpleRng::new(seed)'. The returned path has 'steps + 1' entries
/// and includes 'x0' first, so the same seed reproduces the identical
/// path. See 'milstein_step' for the 'dg' format.
///
/// # Errors
///
/// Propagates the errors of 'milstein_step'; on error no partial path
/// is returned.
#[allow(clippy::too_many_arguments)]
pub fn simulate_milstein<F, G, H>(
    f: &F,
    g: &G,
    dg: &H,
    x0: &[f64],
    t0: f64,
    dt: f64,
    steps: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, StochasticError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
    G: Fn(f64, &[f64]) -> Vec<f64>,
    H: Fn(f64, &[f64]) -> Vec<f64> + ?Sized,
{
    validate_inputs(t0, x0, dt)?;
    let mut rng = SimpleRng::new(seed);
    let mut state = x0.to_vec();
    let mut path = Vec::with_capacity(steps + 1);
    path.push(state.clone());
    for step in 0..steps {
        let t = t0 + step as f64 * dt;
        milstein_step(f, g, dg, t, &mut state, dt, &mut rng)?;
        path.push(state.clone());
    }
    Ok(path)
}

/// Simulates a full path with the method selected by 'method'; the
/// Milstein method requires 'dg' to be 'Some'. This is a convenience
/// dispatcher over 'simulate_euler_maruyama' and 'simulate_milstein'.
///
/// # Errors
///
/// * 'StochasticError::DimensionMismatch' if 'method' is Milstein and
///   'dg' is 'None', in addition to the errors of the selected
///   simulator.
#[allow(clippy::too_many_arguments)]
pub fn simulate_stochastic<F, G, H>(
    method: StochasticMethod,
    f: &F,
    g: &G,
    dg: Option<&H>,
    x0: &[f64],
    t0: f64,
    dt: f64,
    steps: usize,
    seed: u64,
) -> Result<Vec<Vec<f64>>, StochasticError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
    G: Fn(f64, &[f64]) -> Vec<f64>,
    H: Fn(f64, &[f64]) -> Vec<f64> + ?Sized,
{
    match method {
        StochasticMethod::EulerMaruyama => simulate_euler_maruyama(f, g, x0, t0, dt, steps, seed),
        StochasticMethod::Milstein => match dg {
            Some(dg) => simulate_milstein(f, g, dg, x0, t0, dt, steps, seed),
            None => Err(StochasticError::DimensionMismatch(
                "Milstein simulation requires the diffusion derivative dg".to_owned(),
            )),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean(values: &[f64]) -> f64 {
        values.iter().sum::<f64>() / values.len() as f64
    }

    /// Population variance (dividing by N).
    fn variance(values: &[f64]) -> f64 {
        let m = mean(values);
        values
            .iter()
            .map(|value| (value - m) * (value - m))
            .sum::<f64>()
            / values.len() as f64
    }

    fn final_values(paths: &[Vec<Vec<f64>>], component: usize) -> Vec<f64> {
        paths
            .iter()
            .map(|path| path[path.len() - 1][component])
            .collect()
    }

    #[test]
    fn reproducibility_same_seed_identical_different_seed_differs() {
        let f = |_: f64, x: &[f64]| vec![-0.5 * x[0] + x[1], -x[0] - 0.5 * x[1]];
        let g = |_: f64, _: &[f64]| vec![0.4, 0.1, -0.2, 0.3];
        let x0 = [1.0, -1.0];
        let first = simulate_euler_maruyama(&f, &g, &x0, 0.0, 0.05, 50, 42).unwrap();
        let second = simulate_euler_maruyama(&f, &g, &x0, 0.0, 0.05, 50, 42).unwrap();
        let other = simulate_euler_maruyama(&f, &g, &x0, 0.0, 0.05, 50, 43).unwrap();
        assert_eq!(first.len(), 51);
        assert_eq!(first[0], x0.to_vec());
        assert_eq!(first, second);
        assert_ne!(first, other);

        // The dispatcher agrees with the dedicated simulator.
        let dispatched = simulate_stochastic(
            StochasticMethod::EulerMaruyama,
            &f,
            &g,
            None::<&dyn Fn(f64, &[f64]) -> Vec<f64>>,
            &x0,
            0.0,
            0.05,
            50,
            42,
        )
        .unwrap();
        assert_eq!(first, dispatched);
    }

    #[test]
    fn ou_process_final_moments() {
        // dx = -theta x dt + sigma dW, theta = 1.5, sigma = 0.8,
        // x0 = 2, dt = 0.01 to t = 10. Exact mean 2*exp(-15) ~ 0,
        // exact variance sigma^2/(2 theta) * (1 - exp(-2 theta t))
        // = 0.2133 (the transient factor is 1 - exp(-30)).
        let theta = 1.5;
        let sigma = 0.8;
        let f = |_: f64, x: &[f64]| vec![-theta * x[0]];
        let g = |_: f64, _: &[f64]| vec![sigma];
        let mut finals = Vec::with_capacity(200);
        for i in 0..200_u64 {
            let path =
                simulate_euler_maruyama(&f, &g, &[2.0], 0.0, 0.01, 1000, 10_000 + i).unwrap();
            finals.push(path[path.len() - 1][0]);
        }
        let m = mean(&finals);
        let v = variance(&finals);
        let stationary = sigma * sigma / (2.0 * theta);
        eprintln!(
            "OU x0=2 t=10 dt=0.01 200 paths: mean={m:.6} variance={v:.6} stationary={stationary:.6}"
        );
        assert!(m.abs() < 0.15, "OU final mean {m} not within 0.15 of 0");
        assert!(
            (0.75 * stationary..=1.25 * stationary).contains(&v),
            "OU final variance {v} not within 25% of {stationary}"
        );
    }

    #[test]
    fn ou_long_path_time_averaged_variance() {
        // One long path (t to 400 at dt = 0.01); the variance over the
        // second half estimates the stationary variance sigma^2/(2 theta).
        let theta = 1.5;
        let sigma = 0.8;
        let f = |_: f64, x: &[f64]| vec![-theta * x[0]];
        let g = |_: f64, _: &[f64]| vec![sigma];
        let path = simulate_euler_maruyama(&f, &g, &[2.0], 0.0, 0.01, 40_000, 777).unwrap();
        let second_half: Vec<f64> = path[path.len() / 2..]
            .iter()
            .map(|state| state[0])
            .collect();
        let v = variance(&second_half);
        let stationary = sigma * sigma / (2.0 * theta);
        eprintln!("OU long path second-half variance={v:.6} stationary={stationary:.6}");
        assert!(
            (0.7 * stationary..=1.3 * stationary).contains(&v),
            "OU time-averaged variance {v} not within 30% of {stationary}"
        );
    }

    #[test]
    fn pure_diffusion_variance_grows_linearly() {
        // f = 0, g = I_3: each component at t = 1 has variance 1,
        // so the summed per-component variance is approx n = 3.
        let f = |_: f64, _: &[f64]| vec![0.0, 0.0, 0.0];
        let g = |_: f64, _: &[f64]| vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut paths = Vec::with_capacity(200);
        for i in 0..200_u64 {
            paths.push(
                simulate_euler_maruyama(&f, &g, &[0.0, 0.0, 0.0], 0.0, 0.01, 100, 20_000 + i)
                    .unwrap(),
            );
        }
        let mut total = 0.0;
        for component in 0..3 {
            let component_variance = variance(&final_values(&paths, component));
            eprintln!("pure diffusion component {component} variance={component_variance:.6}");
            total += component_variance;
        }
        eprintln!("pure diffusion summed variance={total:.6} expected 3");
        assert!(
            (2.4..=3.6).contains(&total),
            "summed variance {total} not within 20% of 3"
        );
    }

    #[test]
    fn gbm_moments_both_methods() {
        // dx = 0.5 x dt + 0.8 x dW, x0 = 1: E[x(1)] = exp(0.5).
        // Pooled moment check over 400 paths for each method.
        let f = |_: f64, x: &[f64]| vec![0.5 * x[0]];
        let g = |_: f64, x: &[f64]| vec![0.8 * x[0]];
        let dg = |_: f64, _: &[f64]| vec![0.8];
        let expected = 0.5_f64.exp();

        let mut em_finals = Vec::with_capacity(400);
        let mut milstein_finals = Vec::with_capacity(400);
        for i in 0..400_u64 {
            let seed = 30_000 + i;
            let em = simulate_euler_maruyama(&f, &g, &[1.0], 0.0, 0.005, 200, seed).unwrap();
            em_finals.push(em[em.len() - 1][0]);
            let milstein = simulate_milstein(&f, &g, &dg, &[1.0], 0.0, 0.005, 200, seed).unwrap();
            milstein_finals.push(milstein[milstein.len() - 1][0]);
        }
        let em_mean = mean(&em_finals);
        let milstein_mean = mean(&milstein_finals);
        eprintln!(
            "GBM t=1: expected mean={expected:.6} EM mean={em_mean:.6} Milstein mean={milstein_mean:.6}"
        );
        assert!(
            (0.85 * expected..=1.15 * expected).contains(&em_mean),
            "EM E[x(1)] {em_mean} not within 15% of {expected}"
        );
        assert!(
            (0.85 * expected..=1.15 * expected).contains(&milstein_mean),
            "Milstein E[x(1)] {milstein_mean} not within 15% of {expected}"
        );
    }

    #[test]
    fn dimension_mismatch_errors() {
        let mut x = vec![1.0, 2.0];
        let mut rng = SimpleRng::new(1);
        let short_drift = |_: f64, _: &[f64]| vec![1.0];
        let identity = |_: f64, _: &[f64]| vec![1.0, 0.0, 0.0, 1.0];
        assert!(matches!(
            euler_maruyama_step(&short_drift, &identity, 0.0, &mut x, 0.1, &mut rng),
            Err(StochasticError::DimensionMismatch(_))
        ));

        let drift = |_: f64, _: &[f64]| vec![0.0, 0.0];
        let short_diffusion = |_: f64, _: &[f64]| vec![1.0, 0.0, 0.0];
        assert!(matches!(
            euler_maruyama_step(&drift, &short_diffusion, 0.0, &mut x, 0.1, &mut rng),
            Err(StochasticError::DimensionMismatch(_))
        ));
        assert!(matches!(
            milstein_step(
                &drift,
                &identity,
                &short_diffusion,
                0.0,
                &mut x,
                0.1,
                &mut rng
            ),
            Err(StochasticError::DimensionMismatch(_))
        ));

        // Empty state and non-positive dt are rejected as mismatched input.
        let mut empty: Vec<f64> = Vec::new();
        assert!(matches!(
            euler_maruyama_step(&drift, &identity, 0.0, &mut empty, 0.1, &mut rng),
            Err(StochasticError::DimensionMismatch(_))
        ));
        assert!(matches!(
            euler_maruyama_step(&drift, &identity, 0.0, &mut x, 0.0, &mut rng),
            Err(StochasticError::DimensionMismatch(_))
        ));
        assert_eq!(x, vec![1.0, 2.0]);

        // Milstein without dg through the dispatcher is an error.
        assert!(matches!(
            simulate_stochastic(
                StochasticMethod::Milstein,
                &drift,
                &identity,
                None::<&dyn Fn(f64, &[f64]) -> Vec<f64>>,
                &x,
                0.0,
                0.1,
                10,
                1,
            ),
            Err(StochasticError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn milstein_rejects_nondiagonal_diffusion_em_accepts() {
        let mut x = vec![1.0, 1.0];
        let mut rng = SimpleRng::new(9);
        let drift = |_: f64, _: &[f64]| vec![0.0, 0.0];
        let full = |_: f64, _: &[f64]| vec![1.0, 0.5, 0.0, 1.0];
        let dg = |_: f64, _: &[f64]| vec![0.0, 0.0, 0.0, 0.0];
        assert!(matches!(
            milstein_step(&drift, &full, &dg, 0.0, &mut x, 0.01, &mut rng),
            Err(StochasticError::NonDiagonalDiffusion)
        ));
        assert_eq!(x, vec![1.0, 1.0]);
        euler_maruyama_step(&drift, &full, 0.0, &mut x, 0.01, &mut rng).unwrap();
        assert!(x.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn nonfinite_inputs_rejected_state_unchanged() {
        let mut x = vec![1.0, 2.0];
        let mut rng = SimpleRng::new(3);
        let nan_drift = |_: f64, _: &[f64]| vec![f64::NAN, 0.0];
        let identity = |_: f64, _: &[f64]| vec![1.0, 0.0, 0.0, 1.0];
        assert!(matches!(
            euler_maruyama_step(&nan_drift, &identity, 0.0, &mut x, 0.1, &mut rng),
            Err(StochasticError::NonFiniteState)
        ));
        assert_eq!(x, vec![1.0, 2.0]);

        let drift = |_: f64, _: &[f64]| vec![0.0, 0.0];
        let mut bad_state = vec![f64::INFINITY, 0.0];
        assert!(matches!(
            euler_maruyama_step(&drift, &identity, 0.0, &mut bad_state, 0.1, &mut rng),
            Err(StochasticError::NonFiniteState)
        ));
    }
}
