//! Jacobian-free Newton-Krylov implicit BDF1/BDF2 time stepping.
//!
//! This module solves nonlinear semi-discrete systems y' = rhs(t, y) over
//! plain Vec<f64> states without ever forming a Jacobian matrix. Each
//! implicit step solves the BDF residual equation
//!
//! BDF1: (y - y_curr) / dt - rhs(t_new, y) = 0
//! BDF2: (3y - 4y_curr + y_prev) / (2 dt) - rhs(t_new, y) = 0
//!
//! by Newton iteration. The Newton correction equation
//! (alpha I - J_rhs) delta = -R(y), with alpha = 1/dt for BDF1 and
//! alpha = 3/(2 dt) for BDF2, is solved inexactly by the restarted
//! GMRES solver in this module (gmres_matvec), using only
//! matrix-free finite-difference Jacobian-vector products
//!
//! J_R v = alpha v - (rhs(t_new, y + s v) - rhs(t_new, y)) / s,
//!
//! where the forward-difference step is scaled as
//! s = fd_step * (1 + ||y||_2) / ||v||_2 with fd_step = 1e-7 by default
//! (see ImplicitConfig). One right-hand-side evaluation at the current
//! Newton iterate is reused as the base point of every product in that
//! iteration, so each product costs exactly one further evaluation.
//!
//! The local GMRES implementation follows the same restarted pattern as
//! the matrix-based solver in the amg module (modified Gram-Schmidt
//! Arnoldi with one reorthogonalisation pass, Givens rotations applied
//! to the Hessenberg system as columns are generated, and stopping on
//! the true residual recomputed at the start of every restart cycle),
//! but accepts a matvec closure instead of a CSR matrix because the
//! BDF Jacobian is available only implicitly through the right-hand
//! side. The dense-Newton counterpart is integrators::bdf2_integrate,
//! which forms and factors the full finite-difference Jacobian at
//! every iteration; the two agree to Newton tolerance on the same
//! discrete BDF equations.
//!
//! Newton corrections use an Eisenstat-Walker style forcing term: the
//! GMRES relative-residual tolerance for a correction is
//! min(0.5, max(krylov_tol, sqrt(scaled_residual))), so early
//! corrections are cheap and later ones tighten as the residual falls.
//! A backtracking line search halves the correction step (up to 40
//! times) whenever a trial state fails to reduce the residual norm or
//! produces a non-finite right-hand-side value. Convergence is declared
//! when the largest residual is newton_tol times the largest term of the
//! equation, alpha y, the history or the right-hand side.
//!
//! Every failure to converge is reported as
//! ImplicitError::NonConverged with a message naming the Newton
//! iteration count, the total Krylov (Arnoldi) iteration count, and
//! the right-hand-side evaluation count for the failed step.

use std::cell::Cell;
use std::error::Error;
use std::fmt;

/// Maximum number of backtracking halvings in the Newton line search.
const MAX_BACKTRACKS: usize = 40;

/// Errors returned by the Newton-Krylov BDF solvers in this module.
#[derive(Debug, Clone, PartialEq)]
pub enum ImplicitError {
    /// The Newton-Krylov iteration failed to reach the requested
    /// tolerance within the configured iteration budgets, the line
    /// search could not reduce the residual, GMRES broke down, or a
    /// right-hand-side evaluation was non-finite. The message names
    /// the iteration counts achieved.
    NonConverged(String),
    /// A state is empty, two states have different lengths, or the
    /// right-hand side returned a vector of the wrong length.
    DimensionMismatch(String),
    /// A scalar input is invalid: a non-positive or non-finite step
    /// size or time, a non-finite state component, or a configuration
    /// tolerance or iteration budget outside its allowed range.
    InvalidInput(String),
}

impl fmt::Display for ImplicitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonConverged(message) => {
                write!(f, "Newton-Krylov iteration did not converge: {message}")
            }
            Self::DimensionMismatch(message) => write!(f, "dimension mismatch: {message}"),
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl Error for ImplicitError {}

/// Tolerances and iteration budgets for the Newton-Krylov BDF steps.
///
/// The defaults target residuals at the level of the dense solver in
/// integrators (scaled Newton tolerance 1e-11) while keeping the
/// inexact-Newton factors (Krylov tolerance floor, finite-difference
/// step) at levels a forward-difference Jacobian-vector product can
/// actually deliver.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplicitConfig {
    /// Convergence tolerance on the largest residual of the BDF equation,
    /// relative to the largest of its terms.
    pub newton_tol: f64,
    /// Floor for the per-correction GMRES relative-residual tolerance
    /// (the Eisenstat-Walker forcing term described in the module
    /// documentation is clamped below by this value).
    pub krylov_tol: f64,
    /// Maximum number of Newton corrections per implicit step.
    pub max_newton_iterations: usize,
    /// GMRES restart length (Arnoldi basis size per cycle, capped at
    /// the state dimension).
    pub krylov_restart: usize,
    /// Maximum total Arnoldi iterations per Newton correction across
    /// all restart cycles.
    pub max_krylov_iterations: usize,
    /// Relative forward-difference step for Jacobian-vector products:
    /// the perturbation along a unit direction v is
    /// fd_step * (1 + ||y||_2) (scaled by 1 / ||v||_2 in general), so
    /// fd_step = 1e-7 perturbs the state at roughly the 1e-7 level
    /// relative to its current magnitude.
    pub fd_step: f64,
}

impl Default for ImplicitConfig {
    fn default() -> Self {
        Self {
            newton_tol: 1e-11,
            krylov_tol: 1e-8,
            max_newton_iterations: 30,
            krylov_restart: 30,
            max_krylov_iterations: 200,
            fd_step: 1e-7,
        }
    }
}

/// Result of one implicit BDF step, with the work counters for that
/// step.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplicitStepResult {
    /// State at the new time level.
    pub state: Vec<f64>,
    /// Total Newton corrections applied in this step (zero when the
    /// initial guess already satisfied the residual tolerance).
    pub newton_iterations: usize,
    /// Total GMRES Arnoldi iterations across all Newton corrections
    /// in this step.
    pub krylov_iterations: usize,
    /// Total right-hand-side evaluations in this step, including
    /// residual evaluations, line-search trials, and the
    /// finite-difference Jacobian-vector probes.
    pub rhs_evaluations: usize,
}

/// Result of a successful matrix-free GMRES solve.
#[derive(Debug, Clone, PartialEq)]
pub struct GmresMatvecResult {
    /// Solution vector.
    pub x: Vec<f64>,
    /// Total Arnoldi iterations performed across all restarts.
    pub iterations: usize,
    /// Final true relative residual norm(b - A x) / norm(b),
    /// recomputed from the matvec at the converged iterate.
    pub rel_residual: f64,
}

fn validate_config(config: &ImplicitConfig) -> Result<(), ImplicitError> {
    if !config.newton_tol.is_finite() || config.newton_tol <= 0.0 {
        return Err(ImplicitError::InvalidInput(format!(
            "newton_tol must be positive and finite, got {}",
            config.newton_tol
        )));
    }
    if !config.krylov_tol.is_finite() || config.krylov_tol <= 0.0 {
        return Err(ImplicitError::InvalidInput(format!(
            "krylov_tol must be positive and finite, got {}",
            config.krylov_tol
        )));
    }
    if !config.fd_step.is_finite() || config.fd_step <= 0.0 {
        return Err(ImplicitError::InvalidInput(format!(
            "fd_step must be positive and finite, got {}",
            config.fd_step
        )));
    }
    if config.max_newton_iterations == 0 {
        return Err(ImplicitError::InvalidInput(
            "max_newton_iterations must be at least 1".to_string(),
        ));
    }
    if config.krylov_restart == 0 {
        return Err(ImplicitError::InvalidInput(
            "krylov_restart must be at least 1".to_string(),
        ));
    }
    if config.max_krylov_iterations == 0 {
        return Err(ImplicitError::InvalidInput(
            "max_krylov_iterations must be at least 1".to_string(),
        ));
    }
    Ok(())
}

fn checked_state(y: &[f64], name: &str) -> Result<usize, ImplicitError> {
    if y.is_empty() {
        return Err(ImplicitError::DimensionMismatch(format!(
            "{name} must contain at least one component"
        )));
    }
    if y.iter().any(|value| !value.is_finite()) {
        return Err(ImplicitError::InvalidInput(format!(
            "{name} contains a non-finite component"
        )));
    }
    Ok(y.len())
}

fn checked_dt(dt: f64) -> Result<(), ImplicitError> {
    if !dt.is_finite() || dt <= 0.0 {
        return Err(ImplicitError::InvalidInput(format!(
            "step size dt must be positive and finite, got {dt}"
        )));
    }
    Ok(())
}

fn checked_time(t: f64, name: &str) -> Result<(), ImplicitError> {
    if !t.is_finite() {
        return Err(ImplicitError::InvalidInput(format!(
            "{name} must be finite, got {t}"
        )));
    }
    Ok(())
}

fn euclidean_norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn max_norm(values: &[f64]) -> f64 {
    values.iter().fold(0.0_f64, |norm, v| norm.max(v.abs()))
}

fn eval_rhs_counted<F>(
    rhs: &F,
    t: f64,
    y: &[f64],
    n: usize,
    counter: &Cell<usize>,
) -> Result<Vec<f64>, ImplicitError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    counter.set(counter.get() + 1);
    let values = rhs(t, y);
    if values.len() != n {
        return Err(ImplicitError::DimensionMismatch(format!(
            "right-hand side returned {} components for a state of dimension {n} at t = {t}",
            values.len()
        )));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ImplicitError::NonConverged(format!(
            "right-hand side returned a non-finite value at t = {t}"
        )));
    }
    Ok(values)
}

/// Internal GMRES outcome: unlike the public wrapper, an outcome that
/// exhausted the iteration budget still carries the best iterate so
/// the inexact Newton loop can judge it by the true residual.
struct GmresOutcome {
    x: Vec<f64>,
    iterations: usize,
    rel_residual: f64,
    converged: bool,
}

/// Restarted GMRES core over a matvec closure. Starts from x = 0,
/// builds each restart cycle by modified Gram-Schmidt Arnoldi (with
/// one reorthogonalisation pass) and Givens rotations, and stops when
/// the true relative residual norm(b - A x) / norm(b), recomputed via
/// the matvec at the start of a cycle, reaches tol.
fn gmres_core<F>(
    matvec: &mut F,
    b: &[f64],
    restart: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GmresOutcome, ImplicitError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, ImplicitError>,
{
    let n = b.len();
    let rhs_norm = euclidean_norm(b);
    let mut x = vec![0.0_f64; n];
    if rhs_norm == 0.0 {
        return Ok(GmresOutcome {
            x,
            iterations: 0,
            rel_residual: 0.0,
            converged: true,
        });
    }
    let basis_size = restart.min(n);
    let mut iterations = 0_usize;
    loop {
        let product = apply_matvec(matvec, &x, n)?;
        let residual: Vec<f64> = b
            .iter()
            .zip(&product)
            .map(|(&rhs, &value)| rhs - value)
            .collect();
        let beta = euclidean_norm(&residual);
        let rel_residual = beta / rhs_norm;
        if rel_residual <= tol {
            return Ok(GmresOutcome {
                x,
                iterations,
                rel_residual,
                converged: true,
            });
        }
        if iterations >= max_iter {
            return Ok(GmresOutcome {
                x,
                iterations,
                rel_residual,
                converged: false,
            });
        }
        let steps_budget = (max_iter - iterations).min(basis_size);
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(steps_budget + 1);
        basis.push(residual.iter().map(|&value| value / beta).collect());
        let mut hessenberg = vec![vec![0.0_f64; steps_budget]; steps_budget + 1];
        let mut cosines = vec![0.0_f64; steps_budget];
        let mut sines = vec![0.0_f64; steps_budget];
        let mut givens_rhs = vec![0.0_f64; steps_budget + 1];
        givens_rhs[0] = beta;
        let mut steps = 0_usize;
        for column in 0..steps_budget {
            let mut w = apply_matvec(matvec, &basis[column], n)?;
            // Modified Gram-Schmidt with one reorthogonalisation pass.
            for _pass in 0..2 {
                for row in 0..=column {
                    let hij: f64 = basis[row]
                        .iter()
                        .zip(&w)
                        .map(|(&basis_entry, &w_entry)| basis_entry * w_entry)
                        .sum();
                    if hij != 0.0 {
                        hessenberg[row][column] += hij;
                        for (w_entry, &basis_entry) in w.iter_mut().zip(&basis[row]) {
                            *w_entry -= hij * basis_entry;
                        }
                    }
                }
            }
            let h_next = euclidean_norm(&w);
            hessenberg[column + 1][column] = h_next;
            if h_next > 0.0 && column + 1 < steps_budget {
                basis.push(w.iter().map(|&value| value / h_next).collect());
            }
            for index in 0..column {
                let top = hessenberg[index][column];
                let bottom = hessenberg[index + 1][column];
                hessenberg[index][column] = cosines[index] * top + sines[index] * bottom;
                hessenberg[index + 1][column] = -sines[index] * top + cosines[index] * bottom;
            }
            let diagonal_entry = hessenberg[column][column];
            let subdiagonal_entry = hessenberg[column + 1][column];
            let denominator =
                (diagonal_entry * diagonal_entry + subdiagonal_entry * subdiagonal_entry).sqrt();
            let (cosine, sine) = if denominator > 0.0 {
                (
                    diagonal_entry / denominator,
                    subdiagonal_entry / denominator,
                )
            } else {
                (1.0, 0.0)
            };
            cosines[column] = cosine;
            sines[column] = sine;
            hessenberg[column][column] = cosine * diagonal_entry + sine * subdiagonal_entry;
            hessenberg[column + 1][column] = 0.0;
            let g_top = givens_rhs[column];
            let g_bottom = givens_rhs[column + 1];
            givens_rhs[column] = cosine * g_top + sine * g_bottom;
            givens_rhs[column + 1] = -sine * g_top + cosine * g_bottom;
            steps = column + 1;
            if h_next == 0.0 || givens_rhs[column + 1].abs() <= tol * rhs_norm {
                break;
            }
        }
        let mut y = vec![0.0_f64; steps];
        for row in (0..steps).rev() {
            let diagonal_entry = hessenberg[row][row];
            if diagonal_entry == 0.0 || !diagonal_entry.is_finite() {
                return Err(ImplicitError::NonConverged(format!(
                    "GMRES breakdown: zero or non-finite diagonal in the Arnoldi least-squares problem at step {row} after {iterations} iterations"
                )));
            }
            let mut sum = givens_rhs[row];
            for k in row + 1..steps {
                sum -= hessenberg[row][k] * y[k];
            }
            y[row] = sum / diagonal_entry;
        }
        for (k, &yk) in y.iter().enumerate() {
            if yk != 0.0 {
                for (x_entry, &basis_entry) in x.iter_mut().zip(&basis[k]) {
                    *x_entry += yk * basis_entry;
                }
            }
        }
        iterations += steps;
    }
}

fn apply_matvec<F>(matvec: &mut F, vector: &[f64], n: usize) -> Result<Vec<f64>, ImplicitError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, ImplicitError>,
{
    let values = matvec(vector)?;
    if values.len() != n {
        return Err(ImplicitError::DimensionMismatch(format!(
            "matvec returned {} components for a vector of dimension {n}",
            values.len()
        )));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(ImplicitError::NonConverged(
            "matvec returned a non-finite value".to_string(),
        ));
    }
    Ok(values)
}

/// Solves A x = b by restarted GMRES with restart length restart,
/// where the linear operator A is supplied only through the matvec
/// closure.
///
/// Each restart cycle builds an Arnoldi basis for A from the current
/// residual by modified Gram-Schmidt (with one reorthogonalisation
/// pass), updates the Hessenberg least-squares problem with Givens
/// rotations, and minimises the residual over the Krylov subspace.
/// Iteration starts at x = 0 and stops when the true relative
/// residual norm(b - A x) / norm(b), recomputed via the matvec after
/// each restart update, is at most tol. The reported iteration count
/// totals Arnoldi steps across all restarts. A zero right-hand side
/// returns the zero solution with zero iterations.
///
/// # Errors
///
/// Returns ImplicitError::InvalidInput for an empty or non-finite
/// right-hand side, a non-positive or non-finite tolerance,
/// restart == 0, or max_iter == 0. Returns
/// ImplicitError::DimensionMismatch if the matvec returns a vector
/// of the wrong length (a DimensionMismatch from the matvec itself
/// is propagated unchanged). Returns ImplicitError::NonConverged
/// when max_iter Arnoldi steps are exhausted first, when the Arnoldi
/// least-squares problem breaks down with a zero diagonal, or when
/// the matvec returns non-finite values.
pub fn gmres_matvec<F>(
    mut matvec: F,
    b: &[f64],
    restart: usize,
    tol: f64,
    max_iter: usize,
) -> Result<GmresMatvecResult, ImplicitError>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>, ImplicitError>,
{
    if b.is_empty() {
        return Err(ImplicitError::InvalidInput(
            "GMRES requires a non-empty right-hand side".to_string(),
        ));
    }
    if b.iter().any(|value| !value.is_finite()) {
        return Err(ImplicitError::InvalidInput(
            "GMRES right-hand side contains a non-finite component".to_string(),
        ));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(ImplicitError::InvalidInput(format!(
            "GMRES tolerance must be positive and finite, got {tol}"
        )));
    }
    if restart == 0 {
        return Err(ImplicitError::InvalidInput(
            "GMRES restart must be at least 1".to_string(),
        ));
    }
    if max_iter == 0 {
        return Err(ImplicitError::InvalidInput(
            "GMRES max_iter must be at least 1".to_string(),
        ));
    }
    let outcome = gmres_core(&mut matvec, b, restart, tol, max_iter)?;
    if outcome.converged {
        Ok(GmresMatvecResult {
            x: outcome.x,
            iterations: outcome.iterations,
            rel_residual: outcome.rel_residual,
        })
    } else {
        Err(ImplicitError::NonConverged(format!(
            "GMRES did not reach relative tolerance {tol:.3e} within {max_iter} iterations (achieved relative residual {:.3e} after {} iterations)",
            outcome.rel_residual, outcome.iterations
        )))
    }
}

fn with_counts(
    error: ImplicitError,
    t_new: f64,
    newton_iterations: usize,
    krylov_iterations: usize,
    rhs_evaluations: usize,
) -> ImplicitError {
    match error {
        ImplicitError::DimensionMismatch(_) => error,
        ImplicitError::NonConverged(message) => ImplicitError::NonConverged(format!(
            "{message} at t = {t_new} after {newton_iterations} Newton iterations and {krylov_iterations} Krylov iterations ({rhs_evaluations} rhs evaluations)"
        )),
        ImplicitError::InvalidInput(message) => ImplicitError::NonConverged(format!(
            "{message} at t = {t_new} after {newton_iterations} Newton iterations and {krylov_iterations} Krylov iterations ({rhs_evaluations} rhs evaluations)"
        )),
    }
}

/// Shared Newton-Krylov driver. Solves R(y) = alpha * y - history -
/// rhs(t_new, y) = 0 from guess and reports the per-step counters.
fn newton_krylov_solve<F>(
    rhs: &F,
    t_new: f64,
    alpha: f64,
    history: &[f64],
    guess: &[f64],
    config: &ImplicitConfig,
) -> Result<ImplicitStepResult, ImplicitError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    let n = guess.len();
    debug_assert_eq!(history.len(), n);
    let counter = Cell::new(0_usize);
    let mut y = guess.to_vec();
    let mut newton_iterations = 0_usize;
    let mut krylov_iterations = 0_usize;
    loop {
        let f_current = match eval_rhs_counted(rhs, t_new, &y, n, &counter) {
            Ok(values) => values,
            Err(error) => {
                return Err(with_counts(
                    error,
                    t_new,
                    newton_iterations,
                    krylov_iterations,
                    counter.get(),
                ));
            }
        };
        let residual: Vec<f64> = y
            .iter()
            .zip(history.iter().zip(f_current.iter()))
            .map(|(&yi, (&hi, &fi))| alpha * yi - hi - fi)
            .collect();
        // Relative to the terms of the equation, so that a state which is small
        // in its units is solved as well as any other.
        let scale = (alpha.abs() * max_norm(&y))
            .max(max_norm(history))
            .max(max_norm(&f_current));
        let scaled_residual = if scale > 0.0 {
            max_norm(&residual) / scale
        } else {
            0.0
        };
        if scaled_residual <= config.newton_tol {
            return Ok(ImplicitStepResult {
                state: y,
                newton_iterations,
                krylov_iterations,
                rhs_evaluations: counter.get(),
            });
        }
        if newton_iterations >= config.max_newton_iterations {
            return Err(ImplicitError::NonConverged(format!(
                "Newton-Krylov iteration did not converge at t = {t_new} after {newton_iterations} Newton iterations and {krylov_iterations} Krylov iterations ({} rhs evaluations): scaled residual {scaled_residual:.3e} exceeds Newton tolerance {:.3e}",
                counter.get(),
                config.newton_tol
            )));
        }
        // Eisenstat-Walker style forcing term for this correction.
        let eta = scaled_residual.sqrt().max(config.krylov_tol).min(0.5);
        let neg_residual: Vec<f64> = residual.iter().map(|value| -value).collect();
        let y_base = y.clone();
        let f_base = f_current.clone();
        let state_size = euclidean_norm(&y_base)
            .max(euclidean_norm(history) / alpha.abs())
            .max(euclidean_norm(&f_base) / alpha.abs());
        let counter_ref = &counter;
        let mut matvec = |v: &[f64]| -> Result<Vec<f64>, ImplicitError> {
            if v.len() != n {
                return Err(ImplicitError::DimensionMismatch(format!(
                    "Jacobian-vector product received {} components for a state of dimension {n}",
                    v.len()
                )));
            }
            let v_norm = euclidean_norm(v);
            if v_norm == 0.0 {
                return Ok(vec![0.0_f64; n]);
            }
            // Forward-difference step along v, scaled so the
            // perturbation magnitude is fd_step times the size of the
            // state, regardless of the direction norm.
            let step_scale = config.fd_step * state_size / v_norm;
            let y_plus: Vec<f64> = y_base
                .iter()
                .zip(v)
                .map(|(&yi, &vi)| yi + step_scale * vi)
                .collect();
            let f_plus = eval_rhs_counted(rhs, t_new, &y_plus, n, counter_ref)?;
            let mut product = vec![0.0_f64; n];
            for i in 0..n {
                product[i] = alpha * v[i] - (f_plus[i] - f_base[i]) / step_scale;
            }
            Ok(product)
        };
        let outcome = match gmres_core(
            &mut matvec,
            &neg_residual,
            config.krylov_restart,
            eta,
            config.max_krylov_iterations,
        ) {
            Ok(outcome) => outcome,
            Err(error) => {
                return Err(with_counts(
                    error,
                    t_new,
                    newton_iterations,
                    krylov_iterations,
                    counter.get(),
                ));
            }
        };
        krylov_iterations += outcome.iterations;
        let delta = outcome.x;
        if delta.iter().any(|value| !value.is_finite()) {
            return Err(ImplicitError::NonConverged(format!(
                "Newton correction contained a non-finite component at t = {t_new} after {newton_iterations} Newton iterations and {krylov_iterations} Krylov iterations ({} rhs evaluations)",
                counter.get()
            )));
        }
        newton_iterations += 1;
        // Backtracking line search on the Euclidean residual norm:
        // accept the first damped step that strictly reduces it.
        let current_norm = euclidean_norm(&residual);
        let mut lambda = 1.0_f64;
        let mut accepted = false;
        for _backtrack in 0..MAX_BACKTRACKS {
            let y_trial: Vec<f64> = y
                .iter()
                .zip(&delta)
                .map(|(&yi, &di)| yi + lambda * di)
                .collect();
            if y_trial.iter().all(|value| value.is_finite()) {
                match eval_rhs_counted(rhs, t_new, &y_trial, n, &counter) {
                    Ok(f_trial) => {
                        let residual_trial: Vec<f64> = y_trial
                            .iter()
                            .zip(history.iter().zip(f_trial.iter()))
                            .map(|(&yi, (&hi, &fi))| alpha * yi - hi - fi)
                            .collect();
                        let trial_norm = euclidean_norm(&residual_trial);
                        if trial_norm.is_finite() && trial_norm < current_norm {
                            y = y_trial;
                            accepted = true;
                            break;
                        }
                    }
                    Err(ImplicitError::DimensionMismatch(message)) => {
                        return Err(ImplicitError::DimensionMismatch(message));
                    }
                    Err(_) => {
                        // Non-finite trial values: damp and retry.
                    }
                }
            }
            lambda *= 0.5;
        }
        if !accepted {
            return Err(ImplicitError::NonConverged(format!(
                "Newton line search did not reduce the residual after {MAX_BACKTRACKS} backtracks at t = {t_new} (Newton iteration {newton_iterations}, {krylov_iterations} Krylov iterations, {} rhs evaluations): scaled residual {scaled_residual:.3e}",
                counter.get()
            )));
        }
    }
}

/// Takes one implicit-Euler (BDF1) step of size dt by Newton-Krylov
/// iteration, solving (y - y_curr) / dt - rhs(t_new, y) = 0.
///
/// The initial guess is y_curr itself; a BDF1 step has no previous
/// state to extrapolate from, and an explicit-Euler predictor would
/// overshoot on stiff modes.
///
/// # Errors
///
/// Returns ImplicitError::InvalidInput for a non-positive or
/// non-finite dt or t_new, a non-finite component of y_curr, or an
/// invalid configuration. Returns ImplicitError::DimensionMismatch
/// for an empty y_curr or a right-hand side of the wrong length.
/// Returns ImplicitError::NonConverged (naming the Newton, Krylov,
/// and rhs-evaluation counts) when the step does not converge.
pub fn bdf1_step_newton_krylov<F>(
    rhs: &F,
    y_curr: &[f64],
    t_new: f64,
    dt: f64,
    config: &ImplicitConfig,
) -> Result<ImplicitStepResult, ImplicitError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    validate_config(config)?;
    checked_state(y_curr, "current state y_curr")?;
    checked_dt(dt)?;
    checked_time(t_new, "new time t_new")?;
    let alpha = 1.0 / dt;
    let history: Vec<f64> = y_curr.iter().map(|&value| value / dt).collect();
    newton_krylov_solve(rhs, t_new, alpha, &history, y_curr, config)
}

/// Takes one fixed-step BDF2 step of size dt by Newton-Krylov
/// iteration, solving
/// (3y - 4y_curr + y_prev) / (2 dt) - rhs(t_new, y) = 0.
///
/// The initial guess is the extrapolation 2 y_curr - y_prev.
///
/// # Errors
///
/// Returns ImplicitError::InvalidInput for a non-positive or
/// non-finite dt or t_new, a non-finite state component, or an
/// invalid configuration. Returns ImplicitError::DimensionMismatch
/// for empty states, states of different lengths, or a right-hand
/// side of the wrong length. Returns ImplicitError::NonConverged
/// (naming the Newton, Krylov, and rhs-evaluation counts) when the
/// step does not converge.
pub fn bdf2_step_newton_krylov<F>(
    rhs: &F,
    y_curr: &[f64],
    y_prev: &[f64],
    t_new: f64,
    dt: f64,
    config: &ImplicitConfig,
) -> Result<ImplicitStepResult, ImplicitError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    validate_config(config)?;
    let n_curr = checked_state(y_curr, "current state y_curr")?;
    let n_prev = checked_state(y_prev, "previous state y_prev")?;
    if n_curr != n_prev {
        return Err(ImplicitError::DimensionMismatch(format!(
            "current state dimension {n_curr} does not match previous state dimension {n_prev}"
        )));
    }
    checked_dt(dt)?;
    checked_time(t_new, "new time t_new")?;
    let alpha = 3.0 / (2.0 * dt);
    let history: Vec<f64> = y_curr
        .iter()
        .zip(y_prev)
        .map(|(&yc, &yp)| (4.0 * yc - yp) / (2.0 * dt))
        .collect();
    let guess: Vec<f64> = y_curr
        .iter()
        .zip(y_prev)
        .map(|(&yc, &yp)| 2.0 * yc - yp)
        .collect();
    newton_krylov_solve(rhs, t_new, alpha, &history, &guess, config)
}

/// Integrates y' = rhs(t, y) from t0 with fixed-step BDF2 by
/// Newton-Krylov iteration, returning all steps + 1 states including
/// y0 at index 0.
///
/// The first step is implicit Euler (BDF1); every later step is BDF2
/// with the extrapolated guess 2 y_curr - y_prev. This mirrors
/// integrators::bdf2_integrate, but each implicit solve is
/// Jacobian-free: Newton corrections come from matrix-free GMRES
/// instead of a factored dense Jacobian. Callers who need the
/// per-step iteration counts can compose bdf1_step_newton_krylov
/// and bdf2_step_newton_krylov directly.
///
/// # Errors
///
/// Returns the same errors as the step functions: see
/// bdf1_step_newton_krylov and bdf2_step_newton_krylov.
pub fn integrate_bdf2_newton_krylov<F>(
    rhs: &F,
    y0: &[f64],
    t0: f64,
    dt: f64,
    steps: usize,
    config: &ImplicitConfig,
) -> Result<Vec<Vec<f64>>, ImplicitError>
where
    F: Fn(f64, &[f64]) -> Vec<f64>,
{
    validate_config(config)?;
    checked_state(y0, "initial state y0")?;
    checked_dt(dt)?;
    checked_time(t0, "initial time t0")?;
    let mut states: Vec<Vec<f64>> = Vec::with_capacity(steps + 1);
    states.push(y0.to_vec());
    if steps == 0 {
        return Ok(states);
    }
    let t1 = t0 + dt;
    checked_time(t1, "new time t_new")?;
    let y1 = bdf1_step_newton_krylov(rhs, y0, t1, dt, config)?.state;
    states.push(y1);
    for step in 1..steps {
        let y_curr = states[step].clone();
        let y_prev = states[step - 1].clone();
        let t_new = t0 + (step + 1) as f64 * dt;
        checked_time(t_new, "new time t_new")?;
        let y_next = bdf2_step_newton_krylov(rhs, &y_curr, &y_prev, t_new, dt, config)?.state;
        states.push(y_next);
    }
    Ok(states)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrators::bdf2_integrate;

    #[test]
    fn result_scales_with_the_state() {
        // A linear problem: scaling the start scales every state.
        let rhs = |_t: f64, y: &[f64]| vec![-50.0 * y[0], 50.0 * y[0] - y[1]];
        let config = ImplicitConfig::default();
        let solve = |scale: f64| {
            integrate_bdf2_newton_krylov(&rhs, &[scale, 0.0], 0.0, 0.1, 20, &config).unwrap()
        };
        let reference = solve(1.0);
        for scale in [1e-20, 1e-13, 1e-6, 1e12] {
            for (state, unit) in solve(scale).iter().zip(&reference) {
                for (value, unit) in state.iter().zip(unit) {
                    let error = (value / scale - unit).abs();
                    assert!(error < 1e-9, "scale {scale}: error {error}");
                }
            }
        }
    }

    #[test]
    fn stiff_manufactured_solution_matches_cos() {
        // y' = -50 (y - cos t) - sin t has exact solution y = cos t;
        // lambda = 50 is stiff at dt = 0.1 for explicit methods.
        let rhs = |t: f64, y: &[f64]| vec![-50.0 * (y[0] - t.cos()) - t.sin()];
        let dt = 0.1;
        let steps = 20_usize;
        let config = ImplicitConfig::default();
        let states = integrate_bdf2_newton_krylov(&rhs, &[1.0], 0.0, dt, steps, &config).unwrap();
        assert_eq!(states.len(), steps + 1);
        assert_eq!(states[0], vec![1.0]);
        let err = (states[steps][0] - 2.0_f64.cos()).abs();
        println!(
            "stiff manufactured: dt={dt} err={err:.3e} cos(2)={:.15}",
            2.0_f64.cos()
        );
        assert!(err < 1e-3, "stiff manufactured error {err} exceeds 1e-3");
    }

    #[test]
    fn reaction_diffusion_matches_dense_reference() {
        // 1-D semi-discrete Allen-Cahn system on 24 grid points:
        // diffusion (mirrored Neumann ends) plus cubic reaction
        // y - y^3. Integrated to t = 0.5 and compared against the
        // dense-Newton reference in integrators on the same rhs.
        let n = 24_usize;
        let h = 1.0_f64 / (n as f64 - 1.0);
        let diffusion = 0.05_f64;
        let rhs = |_t: f64, y: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0_f64; n];
            for i in 0..n {
                let y_left = if i == 0 { y[1] } else { y[i - 1] };
                let y_right = if i + 1 == n { y[n - 2] } else { y[i + 1] };
                let laplacian = (y_left - 2.0 * y[i] + y_right) / (h * h);
                out[i] = diffusion * laplacian + y[i] - y[i] * y[i] * y[i];
            }
            out
        };
        let y0: Vec<f64> = (0..n)
            .map(|i| 0.5 + 0.3 * (2.0 * std::f64::consts::PI * (i as f64 * h)).sin())
            .collect();
        let dt = 0.01_f64;
        let steps = 50_usize;
        let config = ImplicitConfig::default();

        // Manual stepping through the step APIs so the per-step
        // Newton counts can be bounded directly.
        let mut y_prev = y0.clone();
        let first = bdf1_step_newton_krylov(&rhs, &y_prev, dt, dt, &config).unwrap();
        let mut max_newton_per_step = first.newton_iterations;
        let mut total_krylov = first.krylov_iterations;
        let mut total_rhs = first.rhs_evaluations;
        let mut y_curr = first.state;
        for step in 1..steps {
            let result = bdf2_step_newton_krylov(
                &rhs,
                &y_curr,
                &y_prev,
                (step + 1) as f64 * dt,
                dt,
                &config,
            )
            .unwrap();
            max_newton_per_step = max_newton_per_step.max(result.newton_iterations);
            total_krylov += result.krylov_iterations;
            total_rhs += result.rhs_evaluations;
            y_prev = y_curr;
            y_curr = result.state;
        }
        println!(
            "reaction-diffusion: max Newton/step={max_newton_per_step} total Krylov={total_krylov} total rhs evals={total_rhs} over {steps} steps"
        );
        assert!(
            max_newton_per_step <= 15,
            "reaction-diffusion took {max_newton_per_step} Newton iterations in a step (bound 15)"
        );

        let reference = bdf2_integrate(&rhs, &y0, 0.0, dt, steps).unwrap();
        let diff_manual = y_curr
            .iter()
            .zip(&reference[steps])
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!("reaction-diffusion: manual final diff vs dense reference = {diff_manual:.3e}");
        assert!(
            diff_manual < 1e-6,
            "reaction-diffusion final diff {diff_manual} exceeds 1e-6"
        );

        let trajectory = integrate_bdf2_newton_krylov(&rhs, &y0, 0.0, dt, steps, &config).unwrap();
        assert_eq!(trajectory.len(), steps + 1);
        assert_eq!(trajectory[0], y0);
        let diff_integrated = trajectory[steps]
            .iter()
            .zip(&reference[steps])
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "reaction-diffusion: integrated final diff vs dense reference = {diff_integrated:.3e}"
        );
        assert!(
            diff_integrated < 1e-6,
            "integrated reaction-diffusion diff {diff_integrated} exceeds 1e-6"
        );
    }

    #[test]
    fn blow_up_ode_fails_with_nonconverged() {
        // y' = y^2, y(0) = 1, dt = 1: the BDF1 equation
        // y - 1 - y^2 = 0 has discriminant 1 - 4 < 0, so no real
        // step exists and the solver must report NonConverged.
        let rhs = |_t: f64, y: &[f64]| vec![y[0] * y[0]];
        let config = ImplicitConfig::default();
        let err = integrate_bdf2_newton_krylov(&rhs, &[1.0], 0.0, 1.0, 2, &config).unwrap_err();
        println!("blow-up error: {err}");
        assert!(
            matches!(err, ImplicitError::NonConverged(_)),
            "blow-up error should be NonConverged, got {err:?}"
        );
    }

    #[test]
    fn linear_bdf2_step_matches_direct_dense_solve() {
        // y' = A y + c with A = [[-2, 1], [0.5, -3]], c = [0.3, -0.2].
        // A single BDF2 step must match the direct dense solve of
        // (3/(2dt) I - A) y = (4 y_curr - y_prev) / (2dt) + c.
        let rhs =
            |_t: f64, y: &[f64]| vec![-2.0 * y[0] + y[1] + 0.3, 0.5 * y[0] - 3.0 * y[1] - 0.2];
        let y_prev = [0.5_f64, -0.25];
        let y_curr = [0.8_f64, 0.1];
        let dt = 0.2_f64;
        let t_new = 0.4_f64;
        let config = ImplicitConfig::default();
        let result = bdf2_step_newton_krylov(&rhs, &y_curr, &y_prev, t_new, dt, &config).unwrap();
        let alpha = 3.0 / (2.0 * dt);
        let b = [
            (4.0 * y_curr[0] - y_prev[0]) / (2.0 * dt) + 0.3,
            (4.0 * y_curr[1] - y_prev[1]) / (2.0 * dt) - 0.2,
        ];
        // M = alpha I - A = [[alpha + 2, -1], [-0.5, alpha + 3]].
        let m00 = alpha + 2.0;
        let m01 = -1.0_f64;
        let m10 = -0.5_f64;
        let m11 = alpha + 3.0;
        let det = m00 * m11 - m01 * m10;
        let exact = [
            (m11 * b[0] - m01 * b[1]) / det,
            (m00 * b[1] - m10 * b[0]) / det,
        ];
        let diff = result
            .state
            .iter()
            .zip(&exact)
            .map(|(&a, &e)| (a - e).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "linear BDF2 step: diff vs direct solve = {diff:.3e} newton={} krylov={} rhs={}",
            result.newton_iterations, result.krylov_iterations, result.rhs_evaluations
        );
        assert!(diff < 1e-10, "linear BDF2 step diff {diff} exceeds 1e-10");
        assert!(
            result.newton_iterations <= 5,
            "linear BDF2 step took {} Newton iterations (expected at most 5)",
            result.newton_iterations
        );
    }

    #[test]
    fn gmres_matvec_solves_small_system() {
        // A = [[4, 1], [1, 3]], b = [1, 2] has solution [1/11, 7/11].
        let mut matvec = |v: &[f64]| -> Result<Vec<f64>, ImplicitError> {
            Ok(vec![4.0 * v[0] + v[1], v[0] + 3.0 * v[1]])
        };
        let result = gmres_matvec(&mut matvec, &[1.0, 2.0], 10, 1e-12, 100).unwrap();
        let exact = [1.0 / 11.0, 7.0 / 11.0];
        let diff = result
            .x
            .iter()
            .zip(&exact)
            .map(|(&a, &e)| (a - e).abs())
            .fold(0.0_f64, f64::max);
        println!(
            "gmres_matvec: diff={diff:.3e} iterations={} rel_residual={:.3e}",
            result.iterations, result.rel_residual
        );
        assert!(diff < 1e-10, "GMRES diff {diff} exceeds 1e-10");
        assert!(result.iterations >= 1);
        assert!(result.rel_residual <= 1e-12);
    }

    #[test]
    fn invalid_and_mismatched_inputs_are_reported() {
        let config = ImplicitConfig::default();
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        let err = bdf1_step_newton_krylov(&rhs, &[1.0], 0.1, -0.1, &config).unwrap_err();
        assert!(matches!(err, ImplicitError::InvalidInput(_)), "got {err:?}");
        let bad_rhs = |_t: f64, y: &[f64]| vec![y[0], y[0]];
        let err = integrate_bdf2_newton_krylov(&bad_rhs, &[1.0], 0.0, 0.1, 2, &config).unwrap_err();
        assert!(
            matches!(err, ImplicitError::DimensionMismatch(_)),
            "got {err:?}"
        );
        let err =
            bdf2_step_newton_krylov(&rhs, &[1.0, 2.0], &[1.0], 0.2, 0.1, &config).unwrap_err();
        assert!(
            matches!(err, ImplicitError::DimensionMismatch(_)),
            "got {err:?}"
        );
        let bad_config = ImplicitConfig {
            newton_tol: 0.0,
            ..ImplicitConfig::default()
        };
        let err = bdf1_step_newton_krylov(&rhs, &[1.0], 0.1, 0.1, &bad_config).unwrap_err();
        assert!(matches!(err, ImplicitError::InvalidInput(_)), "got {err:?}");
    }

    #[test]
    fn zero_steps_returns_initial_state() {
        let rhs = |_t: f64, y: &[f64]| vec![-y[0]];
        let config = ImplicitConfig::default();
        let states = integrate_bdf2_newton_krylov(&rhs, &[3.0], 1.5, 0.1, 0, &config).unwrap();
        assert_eq!(states, vec![vec![3.0]]);
    }
}
