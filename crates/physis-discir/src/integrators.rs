//! Time integrators for dense state vectors.
//!
//! This module provides three complementary integrators over plain
//! `Vec<f64>` systems, using only the standard library:
//!
//! - [`bdf2_integrate`] — fixed-step second-order backward differentiation
//!   (BDF2), started by one implicit-Euler (BDF1) step. Each implicit step
//!   is solved by Newton iteration with a finite-difference Jacobian and
//!   Gaussian elimination with partial pivoting. BDF2 is L-stable, so it
//!   remains stable on stiff decay modes at step sizes where explicit
//!   methods would be unstable.
//! - [`velocity_verlet_integrate`] — velocity Verlet for separable
//!   second-order systems `x'' = a(x)`. The method is symplectic, so the
//!   energy error stays bounded with no secular drift for conservative
//!   forces.
//! - [`rk45_integrate`] — adaptive Dormand-Prince Runge-Kutta 5(4) pair
//!   with RMS error control scaled by `atol + rtol * max(|y|, |y_new|)`.
//!   It returns only the final state (no dense output).
//!
//! Right-hand sides are closures returning `Vec<f64>`. A right-hand side
//! whose output length differs from the state length is reported as
//! [`IntegratorError::DimensionMismatch`]; non-finite state or right-hand
//! side values are reported as [`IntegratorError::NonFiniteState`], except
//! inside the adaptive Runge-Kutta step where a non-finite trial step is
//! treated as a rejected step with a reduced step size.

use std::error::Error;
use std::fmt;

/// Scaled Newton convergence tolerance used by the BDF2 implicit solves.
const NEWTON_TOL: f64 = 1e-12;
/// Maximum Newton iterations per implicit BDF step.
const NEWTON_MAX_ITERATIONS: usize = 50;
/// Safety cap on total Runge-Kutta step attempts (accepted plus rejected).
const RK45_MAX_ATTEMPTS: usize = 1_000_000;

/// Errors returned by the integrators in this module.
#[derive(Debug, Clone, PartialEq)]
pub enum IntegratorError {
    /// A state, velocity, acceleration or right-hand side has the wrong
    /// length, or a scalar parameter invalid for the requested scheme
    /// was supplied (for example a non-positive BDF step size).
    DimensionMismatch(String),
    /// An implicit Newton solve failed to converge, produced a singular
    /// system, or the adaptive step size underflowed.
    NewtonFailed(String),
    /// The state, a trial state, or a right-hand side evaluation contained
    /// a non-finite (`NaN` or infinite) value.
    NonFiniteState,
}

impl fmt::Display for IntegratorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch(message) => write!(f, "dimension mismatch: {message}"),
            Self::NewtonFailed(message) => write!(f, "Newton iteration failed: {message}"),
            Self::NonFiniteState => write!(f, "non-finite state"),
        }
    }
}

impl Error for IntegratorError {}

/// Result of an adaptive Dormand-Prince RK45 integration.
#[derive(Debug, Clone, PartialEq)]
pub struct Rk45Result {
    /// State at the final time.
    pub y: Vec<f64>,
    /// Final time reached (equal to the requested end time on success).
    pub t: f64,
    /// Number of accepted steps.
    pub accepted: usize,
    /// Number of rejected steps.
    pub rejected: usize,
}

fn checked_state(y: &[f64], name: &str) -> Result<usize, IntegratorError> {
    if y.is_empty() {
        return Err(IntegratorError::DimensionMismatch(format!(
            "{name} must contain at least one component"
        )));
    }
    if y.iter().any(|value| !value.is_finite()) {
        return Err(IntegratorError::NonFiniteState);
    }
    Ok(y.len())
}

fn eval_rhs<F>(rhs: &F, t: f64, y: &[f64], n: usize) -> Result<Vec<f64>, IntegratorError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let values = rhs(t, y);
    if values.len() != n {
        return Err(IntegratorError::DimensionMismatch(format!(
            "right-hand side returned {} components for a state of dimension {n}",
            values.len()
        )));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(IntegratorError::NonFiniteState);
    }
    Ok(values)
}

fn eval_accel<A>(accel: &A, x: &[f64], n: usize) -> Result<Vec<f64>, IntegratorError>
where
    A: Fn(&[f64]) -> Vec<f64>,
{
    let values = accel(x);
    if values.len() != n {
        return Err(IntegratorError::DimensionMismatch(format!(
            "acceleration returned {} components for a state of dimension {n}",
            values.len()
        )));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(IntegratorError::NonFiniteState);
    }
    Ok(values)
}

fn max_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |norm, v| norm.max(v.abs()))
}

fn solve_linear_system(matrix: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>, IntegratorError> {
    let n = rhs.len();
    if matrix.len() != n || matrix.iter().any(|row| row.len() != n) {
        return Err(IntegratorError::DimensionMismatch(format!(
            "linear system is not square for dimension {n}"
        )));
    }
    let mut aug: Vec<Vec<f64>> = matrix
        .iter()
        .zip(rhs)
        .map(|(row, &value)| {
            let mut extended = row.clone();
            extended.push(value);
            extended
        })
        .collect();
    for col in 0..n {
        let pivot_row = (col..n).max_by(|&a, &b| aug[a][col].abs().total_cmp(&aug[b][col].abs()));
        let pivot_row = match pivot_row {
            Some(row) => row,
            None => {
                return Err(IntegratorError::NewtonFailed(
                    "singular Jacobian in Newton solve".to_string(),
                ));
            }
        };
        let pivot = aug[pivot_row][col];
        if pivot == 0.0 || !pivot.is_finite() {
            return Err(IntegratorError::NewtonFailed(
                "singular Jacobian in Newton solve".to_string(),
            ));
        }
        if pivot_row != col {
            aug.swap(pivot_row, col);
        }
        let pivot = aug[col][col];
        for row in (col + 1)..n {
            let factor = aug[row][col] / pivot;
            if factor != 0.0 {
                let pivot_segment: Vec<f64> = aug[col][col..=n].to_vec();
                for (dest, src) in aug[row].iter_mut().skip(col).zip(pivot_segment.iter()) {
                    *dest -= factor * src;
                }
            }
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = aug[row][n];
        for col in (row + 1)..n {
            sum -= aug[row][col] * solution[col];
        }
        solution[row] = sum / aug[row][row];
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return Err(IntegratorError::NewtonFailed(
            "non-finite solution in Newton linear solve".to_string(),
        ));
    }
    Ok(solution)
}

/// `scale` is the size of the state, which sets the difference step of the
/// components that are much smaller.
fn fd_jacobian<F>(rhs: &F, t: f64, y: &[f64], scale: f64) -> Result<Vec<Vec<f64>>, IntegratorError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let n = y.len();
    let step_scale = f64::EPSILON.cbrt();
    let mut jacobian = vec![vec![0.0; n]; n];
    for col in 0..n {
        let h = step_scale * (scale + y[col].abs());
        let mut y_plus = y.to_vec();
        y_plus[col] += h;
        let mut y_minus = y.to_vec();
        y_minus[col] -= h;
        let f_plus = eval_rhs(rhs, t, &y_plus, n)?;
        let f_minus = eval_rhs(rhs, t, &y_minus, n)?;
        for row in 0..n {
            jacobian[row][col] = (f_plus[row] - f_minus[row]) / (2.0 * h);
        }
    }
    Ok(jacobian)
}

fn newton_implicit_step<F>(
    rhs: &F,
    t_new: f64,
    beta: f64,
    hist: &[f64],
    guess: &[f64],
) -> Result<Vec<f64>, IntegratorError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let n = hist.len();
    if guess.iter().any(|value| !value.is_finite()) {
        return Err(IntegratorError::NewtonFailed(
            "non-finite Newton initial guess".to_string(),
        ));
    }
    let mut y = guess.to_vec();
    let mut last_residual = f64::INFINITY;
    for _ in 0..NEWTON_MAX_ITERATIONS {
        let f = eval_rhs(rhs, t_new, &y, n)?;
        let residual: Vec<f64> = y
            .iter()
            .zip(hist.iter().zip(f.iter()))
            .map(|(&yi, (&hi, &fi))| yi - hi - beta * fi)
            .collect();
        // The size of the state itself, not an absolute floor: a floor would
        // accept the initial guess for any state that is small in its units.
        let scale = max_norm(&y)
            .max(max_norm(hist))
            .max(beta.abs() * max_norm(&f));
        if scale == 0.0 {
            return Ok(y);
        }
        last_residual = max_norm(&residual) / scale;
        if last_residual <= NEWTON_TOL {
            return Ok(y);
        }
        let jacobian = fd_jacobian(rhs, t_new, &y, scale)?;
        let matrix: Vec<Vec<f64>> = (0..n)
            .map(|row| {
                (0..n)
                    .map(|col| {
                        let diagonal = if row == col { 1.0 } else { 0.0 };
                        diagonal - beta * jacobian[row][col]
                    })
                    .collect()
            })
            .collect();
        let neg_residual: Vec<f64> = residual.iter().map(|value| -value).collect();
        let delta = solve_linear_system(&matrix, &neg_residual)?;
        for (yi, di) in y.iter_mut().zip(delta.iter()) {
            *yi += di;
        }
        if y.iter().any(|value| !value.is_finite()) {
            return Err(IntegratorError::NewtonFailed(format!(
                "non-finite Newton iterate at t = {t_new}"
            )));
        }
        // Rounding in a stiff right-hand side can keep the residual above the
        // tolerance when the state no longer moves.
        if max_norm(&delta) <= NEWTON_TOL * scale {
            return Ok(y);
        }
    }
    Err(IntegratorError::NewtonFailed(format!(
        "Newton iteration did not converge within {NEWTON_MAX_ITERATIONS} iterations at t = {t_new} (scaled residual {last_residual:.3e})"
    )))
}

/// Integrates `y' = f(t, y)` with fixed-step BDF2.
///
/// The first step is implicit Euler (BDF1); every later step solves
/// `(3y_{n+1} - 4y_n + y_{n-1}) / (2 dt) = f(t_{n+1}, y_{n+1})` by Newton
/// iteration with a finite-difference Jacobian to a scaled tolerance of
/// 1e-12. Returns all `steps + 1` states, including `y0` at index 0.
///
/// # Errors
///
/// Returns [`IntegratorError::DimensionMismatch`] if `y0` is empty, the
/// right-hand side returns a vector of the wrong length, or `dt` is not
/// positive and finite. Returns [`IntegratorError::NonFiniteState`] for
/// non-finite initial or computed states and
/// [`IntegratorError::NewtonFailed`] if an implicit step does not converge.
pub fn bdf2_integrate<F>(
    rhs: &F,
    y0: &[f64],
    t0: f64,
    dt: f64,
    steps: usize,
) -> Result<Vec<Vec<f64>>, IntegratorError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    checked_state(y0, "initial state")?;
    if !t0.is_finite() {
        return Err(IntegratorError::DimensionMismatch(
            "initial time t0 must be finite".to_string(),
        ));
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err(IntegratorError::DimensionMismatch(format!(
            "BDF2 step size dt must be positive and finite, got {dt}"
        )));
    }
    let mut states: Vec<Vec<f64>> = Vec::with_capacity(steps + 1);
    states.push(y0.to_vec());
    if steps == 0 {
        return Ok(states);
    }
    let t1 = t0 + dt;
    let y1 = newton_implicit_step(rhs, t1, dt, y0, y0)?;
    states.push(y1);
    for step in 1..steps {
        let y_n = states[step].clone();
        let y_prev = states[step - 1].clone();
        let hist: Vec<f64> = y_n
            .iter()
            .zip(y_prev.iter())
            .map(|(&yn, &yp)| (4.0 * yn - yp) / 3.0)
            .collect();
        let guess: Vec<f64> = y_n
            .iter()
            .zip(y_prev.iter())
            .map(|(&yn, &yp)| 2.0 * yn - yp)
            .collect();
        let t_new = t0 + (step + 1) as f64 * dt;
        if !t_new.is_finite() {
            return Err(IntegratorError::NonFiniteState);
        }
        let y_next = newton_implicit_step(rhs, t_new, (2.0 * dt) / 3.0, &hist, &guess)?;
        states.push(y_next);
    }
    Ok(states)
}

/// Integrates a separable second-order system `x'' = a(x)` with velocity
/// Verlet:
///
/// `x_{n+1} = x_n + v_n dt + a(x_n) dt^2 / 2`,
/// `v_{n+1} = v_n + (a(x_n) + a(x_{n+1})) dt / 2`.
///
/// Returns `(x, v)` for every step, including the initial state at index 0,
/// so the returned vector has `steps + 1` entries.
///
/// # Errors
///
/// Returns [`IntegratorError::DimensionMismatch`] if `x0` and `v0` have
/// different (or zero) lengths, the acceleration returns a vector of the
/// wrong length, or `dt` is zero or non-finite. Returns
/// [`IntegratorError::NonFiniteState`] for non-finite initial or computed
/// states.
#[allow(clippy::type_complexity)]
pub fn velocity_verlet_integrate<A>(
    accel: A,
    x0: &[f64],
    v0: &[f64],
    dt: f64,
    steps: usize,
) -> Result<Vec<(Vec<f64>, Vec<f64>)>, IntegratorError>
where
    A: Fn(&[f64]) -> Vec<f64>,
{
    let n = checked_state(x0, "initial position")?;
    let m = checked_state(v0, "initial velocity")?;
    if m != n {
        return Err(IntegratorError::DimensionMismatch(format!(
            "position dimension {n} does not match velocity dimension {m}"
        )));
    }
    if !dt.is_finite() || dt == 0.0 {
        return Err(IntegratorError::DimensionMismatch(format!(
            "Verlet step size dt must be finite and nonzero, got {dt}"
        )));
    }
    let mut states: Vec<(Vec<f64>, Vec<f64>)> = Vec::with_capacity(steps + 1);
    states.push((x0.to_vec(), v0.to_vec()));
    if steps == 0 {
        return Ok(states);
    }
    let mut x = x0.to_vec();
    let mut v = v0.to_vec();
    let mut a = eval_accel(&accel, &x, n)?;
    let half_dt2 = 0.5 * dt * dt;
    for _ in 0..steps {
        let mut x_next: Vec<f64> = x
            .iter()
            .zip(v.iter().zip(a.iter()))
            .map(|(&xi, (&vi, &ai))| xi + vi * dt + ai * half_dt2)
            .collect();
        if x_next.iter().any(|value| !value.is_finite()) {
            return Err(IntegratorError::NonFiniteState);
        }
        let a_next = eval_accel(&accel, &x_next, n)?;
        let mut v_next: Vec<f64> = Vec::with_capacity(n);
        for i in 0..n {
            v_next.push(v[i] + 0.5 * (a[i] + a_next[i]) * dt);
        }
        if v_next.iter().any(|value| !value.is_finite()) {
            return Err(IntegratorError::NonFiniteState);
        }
        std::mem::swap(&mut x, &mut x_next);
        v = v_next;
        a = a_next;
        states.push((x.clone(), v.clone()));
    }
    Ok(states)
}

fn rk45_step<F>(rhs: &F, t: f64, h: f64, y: &[f64]) -> Result<(Vec<f64>, Vec<f64>), IntegratorError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let n = y.len();
    const C: [f64; 7] = [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0];
    const A: [[f64; 6]; 7] = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
        [
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
            0.0,
            0.0,
        ],
        [
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
            0.0,
        ],
        [
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
        ],
    ];
    const ERROR_COEFFS: [f64; 7] = [
        35.0 / 384.0 - 5179.0 / 57600.0,
        0.0,
        500.0 / 1113.0 - 7571.0 / 16695.0,
        125.0 / 192.0 - 393.0 / 640.0,
        -2187.0 / 6784.0 - (-92097.0 / 339200.0),
        11.0 / 84.0 - 187.0 / 2100.0,
        -1.0 / 40.0,
    ];
    let mut ks: Vec<Vec<f64>> = Vec::with_capacity(7);
    let mut y_new: Option<Vec<f64>> = None;
    for stage in 0..7 {
        let mut y_stage = y.to_vec();
        if stage > 0 {
            for prev in 0..stage {
                let coeff = A[stage][prev];
                if coeff != 0.0 {
                    for i in 0..n {
                        y_stage[i] += h * coeff * ks[prev][i];
                    }
                }
            }
        }
        if y_stage.iter().any(|value| !value.is_finite()) {
            return Err(IntegratorError::NonFiniteState);
        }
        if stage == 6 {
            y_new = Some(y_stage.clone());
        }
        let k = eval_rhs(rhs, t + C[stage] * h, &y_stage, n)?;
        ks.push(k);
    }
    let y_new = match y_new {
        Some(state) => state,
        None => {
            return Err(IntegratorError::NewtonFailed(
                "Runge-Kutta stage construction failed".to_string(),
            ));
        }
    };
    let mut error_est = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for (coeff, k_stage) in ERROR_COEFFS.iter().zip(ks.iter()) {
            sum += coeff * k_stage[i];
        }
        error_est[i] = h * sum;
    }
    Ok((y_new, error_est))
}

/// Integrates `y' = f(t, y)` from `t0` to `t1` with adaptive
/// Dormand-Prince Runge-Kutta 5(4).
///
/// The local error estimate is the RMS norm of the difference between the
/// fifth- and fourth-order solutions, scaled componentwise by
/// `atol + rtol * max(|y|, |y_new|)`. A step is accepted when this norm is
/// at most 1. After every attempt the step size is multiplied by
/// `0.9 * err^(-1/5)`, clamped to `[0.2, 5]`. The initial step size is
/// `(t1 - t0) / 100`. Backward integration (`t1 < t0`) is supported.
///
/// # Errors
///
/// Returns [`IntegratorError::DimensionMismatch`] if `y0` is empty, the
/// right-hand side returns a vector of the wrong length, either time is
/// non-finite, or a tolerance is negative, non-finite, or both are zero.
/// Returns [`IntegratorError::NonFiniteState`] for a non-finite initial
/// state and [`IntegratorError::NewtonFailed`] if the step size underflows
/// or the attempt cap is exceeded.
pub fn rk45_integrate<F>(
    rhs: &F,
    y0: &[f64],
    t0: f64,
    t1: f64,
    rtol: f64,
    atol: f64,
) -> Result<Rk45Result, IntegratorError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let n = checked_state(y0, "initial state")?;
    if !t0.is_finite() || !t1.is_finite() {
        return Err(IntegratorError::DimensionMismatch(
            "initial and final times must be finite".to_string(),
        ));
    }
    if !rtol.is_finite() || rtol < 0.0 || !atol.is_finite() || atol < 0.0 {
        return Err(IntegratorError::DimensionMismatch(format!(
            "tolerances must be finite and nonnegative (rtol = {rtol}, atol = {atol})"
        )));
    }
    if rtol == 0.0 && atol == 0.0 {
        return Err(IntegratorError::DimensionMismatch(
            "rtol and atol must not both be zero".to_string(),
        ));
    }
    if t1 == t0 {
        return Ok(Rk45Result {
            y: y0.to_vec(),
            t: t0,
            accepted: 0,
            rejected: 0,
        });
    }
    let forward = t1 > t0;
    let mut y = y0.to_vec();
    let mut t = t0;
    let mut h = (t1 - t0) / 100.0;
    let mut accepted = 0_usize;
    let mut rejected = 0_usize;
    let mut attempts = 0_usize;
    while (forward && t < t1) || (!forward && t > t1) {
        attempts += 1;
        if attempts > RK45_MAX_ATTEMPTS {
            return Err(IntegratorError::NewtonFailed(format!(
                "Runge-Kutta step attempt limit ({RK45_MAX_ATTEMPTS}) exceeded at t = {t}"
            )));
        }
        let remaining = t1 - t;
        let mut reaches_end = false;
        if h.abs() >= remaining.abs() {
            h = remaining;
            reaches_end = true;
        }
        let step_outcome = rk45_step(rhs, t, h, &y);
        let (y_new, error_norm) = match step_outcome {
            Ok((candidate, error_est)) => {
                let mut sum_sq = 0.0;
                for i in 0..n {
                    let scale = atol + rtol * y[i].abs().max(candidate[i].abs());
                    let term = if scale == 0.0 {
                        if error_est[i] == 0.0 {
                            0.0
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        error_est[i] / scale
                    };
                    sum_sq += term * term;
                }
                let norm = (sum_sq / n as f64).sqrt();
                (candidate, norm)
            }
            Err(IntegratorError::NonFiniteState) => {
                rejected += 1;
                h *= 0.2;
                if h == 0.0 || !h.is_finite() || t + h == t {
                    return Err(IntegratorError::NewtonFailed(format!(
                        "Runge-Kutta step size underflow at t = {t}"
                    )));
                }
                continue;
            }
            Err(other) => return Err(other),
        };
        let factor = if error_norm == 0.0 {
            5.0
        } else if error_norm.is_finite() {
            (0.9 * error_norm.powf(-1.0 / 5.0)).clamp(0.2, 5.0)
        } else {
            0.2
        };
        if error_norm <= 1.0 {
            let t_next = if reaches_end { t1 } else { t + h };
            if t_next == t {
                return Err(IntegratorError::NewtonFailed(format!(
                    "Runge-Kutta step size underflow at t = {t}"
                )));
            }
            y = y_new;
            t = t_next;
            accepted += 1;
        } else {
            rejected += 1;
        }
        h *= factor;
        if h == 0.0 || !h.is_finite() {
            return Err(IntegratorError::NewtonFailed(format!(
                "Runge-Kutta step size underflow at t = {t}"
            )));
        }
    }
    Ok(Rk45Result {
        y,
        t,
        accepted,
        rejected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bdf2_result_scales_with_the_state() {
        // A linear problem: scaling the start scales every state.
        let rhs = |_t: f64, y: &[f64]| vec![-50.0 * y[0], 50.0 * y[0] - y[1]];
        let solve = |scale: f64| bdf2_integrate(&rhs, &[scale, 0.0], 0.0, 0.1, 20).unwrap();
        let reference = solve(1.0);
        for scale in [1e-20, 1e-13, 1e-6, 1e12] {
            for (state, unit) in solve(scale).iter().zip(&reference) {
                for (value, unit) in state.iter().zip(unit) {
                    let error = (value / scale - unit).abs();
                    assert!(error < 1e-10, "scale {scale}: error {error}");
                }
            }
        }
    }

    #[test]
    fn bdf2_decay_shows_second_order() {
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        let exact = (-1.0_f64).exp();
        let mut errors = Vec::new();
        for dt in [0.1_f64, 0.05, 0.025] {
            let steps = (1.0 / dt).round() as usize;
            let states = bdf2_integrate(&rhs, &[1.0], 0.0, dt, steps).unwrap();
            assert_eq!(states.len(), steps + 1);
            assert_eq!(states[0], vec![1.0]);
            let err = (states[steps][0] - exact).abs();
            errors.push(err);
        }
        let ratio_one = errors[0] / errors[1];
        let ratio_two = errors[1] / errors[2];
        assert!(
            ratio_one > 3.0 && ratio_one < 5.0,
            "first BDF2 error ratio {ratio_one} outside (3, 5); errors: {errors:?}"
        );
        assert!(
            ratio_two > 3.0 && ratio_two < 5.0,
            "second BDF2 error ratio {ratio_two} outside (3, 5); errors: {errors:?}"
        );
    }

    #[test]
    fn bdf2_stiff_manufactured_solution() {
        let rhs = |t: f64, y: &[f64]| vec![-50.0 * (y[0] - t.cos()) - t.sin()];
        let dt = 0.05;
        let steps = 40_usize;
        let states = bdf2_integrate(&rhs, &[1.0], 0.0, dt, steps).unwrap();
        let err = (states[steps][0] - 2.0_f64.cos()).abs();
        assert!(
            err < 1e-3,
            "stiff manufactured BDF2 error {err} at t = 2 exceeds 1e-3"
        );
    }

    #[test]
    fn velocity_verlet_energy_stays_bounded() {
        let accel = |x: &[f64]| vec![-x[0]];
        let dt = 0.05;
        let steps = 20_000_usize;
        let states = velocity_verlet_integrate(accel, &[1.0], &[0.0], dt, steps).unwrap();
        assert_eq!(states.len(), steps + 1);
        let energy = |state: &(Vec<f64>, Vec<f64>)| {
            0.5 * (state.1[0] * state.1[0] + state.0[0] * state.0[0])
        };
        let e0 = energy(&states[0]);
        let drift_first_100 = states[..=100]
            .iter()
            .map(|state| (energy(state) - e0).abs())
            .fold(0.0_f64, f64::max);
        let drift_second_half = states[10_000..]
            .iter()
            .map(|state| (energy(state) - e0).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            drift_second_half < 1.5 * drift_first_100,
            "Verlet energy drift grew secularly: first 100 steps {drift_first_100}, second half {drift_second_half}"
        );
        let index_at_10 = (10.0 / dt).round() as usize;
        let position_err = (states[index_at_10].0[0] - 10.0_f64.cos()).abs();
        assert!(
            position_err < 0.02,
            "Verlet position error at t = 10 is {position_err}"
        );
        let verlet_final_err = (energy(&states[steps]) - e0).abs();
        let mut x = 1.0;
        let mut v = 0.0;
        for _ in 0..steps {
            let next_x = x + v * dt;
            let next_v = v - x * dt;
            x = next_x;
            v = next_v;
        }
        let euler_final_err = (0.5 * (v * v + x * x) - e0).abs();
        assert!(
            verlet_final_err < euler_final_err,
            "Verlet final energy error {verlet_final_err} is not below explicit Euler error {euler_final_err}"
        );
    }

    #[test]
    fn rk45_decay_meets_tolerance() {
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        let result = rk45_integrate(&rhs, &[1.0], 0.0, 2.0, 1e-9, 1e-12).unwrap();
        let err = (result.y[0] - (-2.0_f64).exp()).abs();
        assert!(err < 1e-7, "RK45 decay error {err} exceeds 1e-7");
        assert!(
            result.accepted >= 10,
            "RK45 decay accepted only {} steps",
            result.accepted
        );
        assert!((result.t - 2.0).abs() < 1e-12);
    }

    #[test]
    fn rk45_oscillator_phase_error_is_small() {
        let rhs = |_t: f64, y: &[f64]| vec![y[1], -y[0]];
        let result = rk45_integrate(&rhs, &[1.0, 0.0], 0.0, 20.0, 1e-8, 1e-10).unwrap();
        let exact_x = 20.0_f64.cos();
        let exact_v = -20.0_f64.sin();
        let err = (result.y[0] - exact_x)
            .abs()
            .max((result.y[1] - exact_v).abs());
        assert!(
            err < 1e-4,
            "RK45 oscillator error {err} at t = 20 exceeds 1e-4"
        );
        assert!(result.accepted >= 10);
    }

    #[test]
    fn rk45_tight_tolerance_rejects_steps_and_stays_finite() {
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        let result = rk45_integrate(&rhs, &[1.0], 0.0, 2.0, 1e-12, 1e-14).unwrap();
        assert!(
            result.rejected > 0,
            "tight RK45 run reported no rejected steps (accepted = {})",
            result.accepted
        );
        assert!(result.y.iter().all(|value| value.is_finite()));
        assert!(result.t.is_finite());
        let err = (result.y[0] - (-2.0_f64).exp()).abs();
        assert!(err < 1e-6, "tight RK45 decay error {err} exceeds 1e-6");
    }

    #[test]
    fn zero_steps_returns_initial_state() {
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        let states = bdf2_integrate(&rhs, &[3.0], 1.5, 0.1, 0).unwrap();
        assert_eq!(states, vec![vec![3.0]]);
        let accel = |x: &[f64]| vec![-x[0]];
        let pairs = velocity_verlet_integrate(accel, &[1.0], &[2.0], 0.1, 0).unwrap();
        assert_eq!(pairs, vec![(vec![1.0], vec![2.0])]);
        let result = rk45_integrate(&rhs, &[3.0], 1.5, 1.5, 1e-9, 1e-12).unwrap();
        assert_eq!(result.y, vec![3.0]);
        assert_eq!(result.accepted, 0);
        assert_eq!(result.rejected, 0);
    }

    #[test]
    fn dimension_mismatches_are_reported() {
        let bad_rhs = |_t: f64, y: &[f64]| vec![y[0], y[0]];
        assert!(matches!(
            bdf2_integrate(&bad_rhs, &[1.0], 0.0, 0.1, 2),
            Err(IntegratorError::DimensionMismatch(_))
        ));
        let bad_accel = |x: &[f64]| vec![-x[0], -x[0]];
        assert!(matches!(
            velocity_verlet_integrate(bad_accel, &[1.0], &[0.0], 0.1, 2),
            Err(IntegratorError::DimensionMismatch(_))
        ));
        let accel = |x: &[f64]| vec![-x[0]];
        assert!(matches!(
            velocity_verlet_integrate(accel, &[1.0, 2.0], &[0.0], 0.1, 2),
            Err(IntegratorError::DimensionMismatch(_))
        ));
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        assert!(matches!(
            rk45_integrate(&rhs, &[], 0.0, 1.0, 1e-9, 1e-12),
            Err(IntegratorError::DimensionMismatch(_))
        ));
    }

    #[test]
    fn nonfinite_initial_states_are_reported() {
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        assert!(matches!(
            bdf2_integrate(&rhs, &[f64::NAN], 0.0, 0.1, 2),
            Err(IntegratorError::NonFiniteState)
        ));
        assert!(matches!(
            rk45_integrate(&rhs, &[f64::INFINITY], 0.0, 1.0, 1e-9, 1e-12),
            Err(IntegratorError::NonFiniteState)
        ));
    }
}
